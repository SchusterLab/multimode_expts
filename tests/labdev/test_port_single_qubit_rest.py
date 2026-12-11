"""Ports of the remaining single-qubit experiments (experiments/single_qubit/* with no mmlab counterpart before
2026-12-11): the coupler experiments, flux sweep, randomized benchmarking, cavity spectroscopy, phase sweeps, parity
measurement, active-reset single shot, fast reset test, and the rest. Each compiles on the pinned config and acquires on
MockQickSocV2; the tests check the key pulses and sweeps against v1's intent and the data shapes v1's analysis reads.
Expt keys as in configs/experiment_config.yml or the v1 docstrings (points and reps cut down)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from mmlab import config  # noqa: E402
from mmlab.experiments.qsim._v1_clock import v1_tproc_cycles  # noqa: E402,F401
from mmlab.hw import V1_TPROC_MHZ  # noqa: E402,F401
from mmlab.mock import MockQickSocV2  # noqa: E402
from tests.labdev.test_mmlab_core import SOCCFG, with_expt  # noqa: E402

F2 = 1 / SOCCFG.cycles2us(1)                      # v2 tProc MHz
REPS = 10
G = 1 / 32766                                     # one DAC unit as a v2 gain


@pytest.fixture(scope="module")
def cfg():
    return config.pinned()


def noisy(n, reads, _rng=np.random.default_rng(1)):
    return [_rng.normal(100, 30, size=(n * nr, 2)) for nr in reads]


def make(cls, cfg, respond=None, **expt):
    """An Experiment of `cls` on the pinned cfg + expt, with a MockQickSocV2, without the slab constructor."""
    x = cls.__new__(cls)
    x.cfg = with_expt(cfg, **expt)
    x.soccfg = SOCCFG
    x.im = {x.cfg.aliases.soc: MockQickSocV2(SOCCFG, respond=respond)}
    return x


def pulses_on(prog, ch):
    """Names of the pulses played on gen `ch`, in program order, without the phase resets."""
    return [m.name for m in prog.macro_list
            if type(m).__name__ == "Pulse" and m.ch == ch and not m.name.startswith("phrst")]


def par(prog, name, key):
    return prog.get_pulse_param(name, key, as_array=True)


def v2_wait_plain(t0, dt, n):
    """A swept wait as mmlab _sweeps.wait_sweep builds it from the labelled start and step."""
    return np.round(t0 * F2) / F2 + np.round(dt * F2) / F2 * np.arange(n)


def reads(active_reset, pre_selection_reset=True):
    return 1 + (2 + pre_selection_reset if active_reset else 0)   # ge + ef reset (+ g herald) + final


# ==== coupler: t1, pulse probe, Ramsey/CPMG, length and amplitude Rabi ==============================================
# ---- coupler experiments (manipulate-line drive, coupler-state-selective readout swap) ----------------------------
def v1_coupler_wait(t0, dt, n):
    """A coupler wait as v1 played it (us2cycles with the 399.36 MHz manipulate gen clock, waited in 430.08 MHz tProc
    cycles), start and step separately, the step snapped to the v2 tProc cycle."""
    t0, dt = round(t0 * 399.36) / V1_TPROC_MHZ, round(dt * 399.36) / V1_TPROC_MHZ
    return np.round(t0 * F2) / F2 + np.round(dt * F2) / F2 * np.arange(n)


def check_swap(p, cfg, f0g1=None):
    """The readout swap: g0-e0, e0-f0 pi on the qubit line, f0-g1 pi on the sideband line, e0-f0 pi."""
    assert list(p.swap_pulse[4]) == [2, 2, 0, 2] and list(p.swap_pulse[5]) == ["gauss", "gauss", "flat_top", "gauss"]
    if f0g1 is not None:
        assert p.swap_pulse[0][2] == pytest.approx(f0g1)
        assert cfg.device.multiphoton.pi["fn-gn+1"].frequency[0] != f0g1      # restored after the build
    swap = [m.name for m in p.macro_list if type(m).__name__ == "Pulse" and m.name.startswith("swap_")]
    assert len(swap) == 4


@pytest.mark.parametrize("ptype, v1clock", [("const", True), ("gauss", True), ("const", False)])
def test_t1_coupler(cfg, ptype, v1clock):
    from mmlab.experiments.single_qubit.t1_coupler import T1CouplerExperiment
    e = dict(start=0.1, step=2.0, expts=8, freq=5100.0, gain=3000, length=0.4, sigma=0.05, pulse_type=ptype,
             t1_coupler_v1_wait_clock=v1clock, f0g1_freq=1990.0)
    x = make(T1CouplerExperiment, cfg, respond=noisy, **e)
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (8,), k
    assert np.allclose(d["xpts"], 0.1 + 2.0 * np.arange(8))
    p = x.prog
    mch = p._ch(p.man_ch)
    assert mch == 3 and pulses_on(p, mch) == ["coupler_pi"]
    assert p.get_pulse_param("coupler_pi", "freq") == pytest.approx(5100.0, abs=1e-3)
    assert p.get_pulse_param("coupler_pi", "gain") == pytest.approx(3000 * G, abs=1e-6)
    want_len = 0.4 if ptype == "const" else 0.2
    assert p.get_pulse_param("coupler_pi", "total_length" if ptype == "gauss" else "length") == \
        pytest.approx(want_len, abs=3e-3)
    want = v1_coupler_wait(0.1, 2.0, 8) if v1clock else v2_wait_plain(0.1, 2.0, 8)
    assert np.allclose(p.get_time_param("wait", "t", as_array=True), want, atol=1e-6)
    if v1clock:                                     # 7.1 % short of the labelled wait, as v1 played it
        assert want[-1] / d["xpts"][-1] == pytest.approx(399.36 / 430.08, rel=2e-3)
    check_swap(p, cfg, f0g1=1990.0)
    x.analyze()


def test_t1_coupler_needs_params(cfg):
    from mmlab.experiments.single_qubit.t1_coupler import T1CouplerExperiment
    x = make(T1CouplerExperiment, cfg, start=0, step=1, expts=3, gain=1000, length=0.4)
    with pytest.raises(KeyError, match="freq"):
        x.acquire()
    x = make(T1CouplerExperiment, cfg, start=0, step=1, expts=3, pulse_type="flat_top")
    with pytest.raises(ValueError, match="not supported"):
        x.acquire()


@pytest.mark.parametrize("coupler_f", [False, True])
def test_pulse_probe_coupler(cfg, coupler_f):
    from mmlab.experiments.single_qubit.pulse_probe_coupler_spectroscopy import (
        PulseProbeCouplerSpectroscopyExperiment)
    x = make(PulseProbeCouplerSpectroscopyExperiment, cfg, respond=noisy, start=5000, step=0.5, expts=11, gain=2000,
             length=2.0, coupler_f=coupler_f)
    if coupler_f:
        x.cfg.device.coupler = {"pulses": {"pi_ge": {"freq": [5120.0], "gain": [4000], "length": [0.3],
                                                     "sigma": [0.05], "type": ["const"]}}}
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (11,), k
    p = x.prog
    mch = p._ch(p.man_ch)
    assert pulses_on(p, mch) == (["coupler_pi", "probe", "coupler_pi_180"] if coupler_f else ["probe"])
    assert np.allclose(par(p, "probe", "freq"), d["xpts"], atol=1e-3)
    assert p.get_pulse_param("probe", "gain") == pytest.approx(2000 * G, abs=1e-6)
    assert p.get_pulse_param("probe", "length") == pytest.approx(2.0, abs=3e-3)
    if coupler_f:
        assert p.get_pulse_param("coupler_pi_180", "phase") == pytest.approx(180, abs=1e-3)
        assert p.get_pulse_param("coupler_pi", "length") == pytest.approx(0.3, abs=3e-3)
    check_swap(p, cfg)
    x.analyze()


def test_pulse_probe_coupler_active_reset(cfg):
    from mmlab.experiments.single_qubit.pulse_probe_coupler_spectroscopy import (
        PulseProbeCouplerSpectroscopyExperiment)
    x = make(PulseProbeCouplerSpectroscopyExperiment, cfg, respond=noisy, start=5000, step=0.5, expts=5, gain=2000,
             length=1.0, active_reset=True)
    d = x.acquire()
    assert d["avgi"].shape == (5,)
    assert x.prog.asm().count("JUMP") >= 2          # ge and ef conditional pi


@pytest.mark.parametrize("ptype, echoes, rf", [("const", 0, 1.0), ("gauss", 0, -0.5), ("const", 2, 1.0)])
def test_ramsey_coupler(cfg, ptype, echoes, rf):
    from mmlab.experiments.single_qubit.ramsey_coupler import RamseyCouplerExperiment
    e = dict(start=0.2, step=0.1, expts=9, ramsey_freq=rf, freq=5100.0, gain=1500, length=0.1, sigma=0.02,
             pulse_type=ptype, echoes=echoes, pi_gain=3000, pi_length=0.1, pi_sigma=0.02)
    x = make(RamseyCouplerExperiment, cfg, respond=noisy, **e)
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (9,), k
    p = x.prog
    mch = p._ch(p.man_ch)
    names = pulses_on(p, mch)
    assert names == ["coupler_pi2"] + ["coupler_pi_echo"] * echoes + ["coupler_pi2_2"]
    assert np.allclose(par(p, "coupler_pi2_2", "phase") % 360, (360 * rf * 0.1 * np.arange(9)) % 360, atol=1e-2)
    assert p.get_pulse_param("coupler_pi2", "phase") == pytest.approx(0, abs=1e-6)
    assert p.get_pulse_param("coupler_pi2", "gain") == pytest.approx(1500 * G, abs=1e-6)
    if echoes:
        assert p.get_pulse_param("coupler_pi_echo", "phase") == pytest.approx(90, abs=1e-3)
        assert p.get_pulse_param("coupler_pi_echo", "gain") == pytest.approx(3000 * G, abs=1e-6)
        assert np.allclose(p.get_time_param("wait", "t", as_array=True), v1_coupler_wait(0.05, 0.025, 9), atol=1e-6)
        assert np.allclose(p.get_time_param("wait_echo0", "t", as_array=True), v1_coupler_wait(0.1, 0.05, 9),
                           atol=1e-6)
        assert np.allclose(p.get_time_param("wait_echo1", "t", as_array=True), v1_coupler_wait(0.05, 0.025, 9),
                           atol=1e-6)
    else:
        assert np.allclose(p.get_time_param("wait", "t", as_array=True), v1_coupler_wait(0.2, 0.1, 9), atol=1e-6)
    check_swap(p, cfg)
    x.analyze()


def test_ramsey_coupler_labelled_wait_and_fallback(cfg):
    from mmlab.experiments.single_qubit.ramsey_coupler import RamseyCouplerExperiment
    # no pi_* overrides: the echo pi derives from the hpi overrides with gain x2 (v1 fallback)
    x = make(RamseyCouplerExperiment, cfg, respond=noisy, start=0.2, step=0.1, expts=5, ramsey_freq=1.0, freq=5100.0,
             gain=1500, length=0.1, echoes=1, ramsey_v1_wait_clock=False)
    x.acquire()
    p = x.prog
    assert p.get_pulse_param("coupler_pi_echo", "gain") == pytest.approx(3000 * G, abs=1e-6)
    assert np.allclose(p.get_time_param("wait", "t", as_array=True), v2_wait_plain(0.1, 0.05, 5), atol=1e-6)


@pytest.mark.parametrize("ptype", ["const", "gauss"])
def test_length_rabi_coupler(cfg, ptype):
    from mmlab.experiments.single_qubit.length_rabi_coupler import LengthRabiCouplerExperiment
    x = make(LengthRabiCouplerExperiment, cfg, respond=noisy, start=0.0, step=0.1, expts=4, freq=5100.0, gain=2500,
             pulse_type=ptype)
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (4,), k
    assert np.allclose(d["xpts"], 0.1 * np.arange(4))
    p = x.prog                                      # the last point, length 0.3 us
    mch = p._ch(p.man_ch)
    assert pulses_on(p, mch) == ["coupler_len_rabi"]
    key = "length" if ptype == "const" else "total_length"
    assert p.get_pulse_param("coupler_len_rabi", key) == pytest.approx(0.3, abs=3e-3)
    assert p.get_pulse_param("coupler_len_rabi", "gain") == pytest.approx(2500 * G, abs=1e-6)
    check_swap(p, cfg)
    x.analyze()


def test_length_rabi_coupler_zero_and_subcycle(cfg):
    from mmlab.experiments.single_qubit.length_rabi_coupler import LengthRabiCouplerExperiment
    x = make(LengthRabiCouplerExperiment, cfg, start=0.0, step=0.1, expts=1, freq=5100.0, gain=2500)
    x.acquire()
    assert pulses_on(x.prog, x.prog._ch(x.prog.man_ch)) == []          # length 0: no drive, as v1
    x = make(LengthRabiCouplerExperiment, cfg, start=0.001, step=0.1, expts=1, freq=5100.0, gain=2500)
    with pytest.raises(ValueError, match="generator cycle"):
        x.acquire()


@pytest.mark.parametrize("ptype", ["gauss", "const"])
def test_amplitude_rabi_coupler(cfg, ptype):
    from mmlab.experiments.single_qubit.amplitude_rabi_coupler import AmplitudeRabiCouplerExperiment
    x = make(AmplitudeRabiCouplerExperiment, cfg, respond=noisy, start=0, step=1000, expts=11, freq=5100.0,
             sigma=0.05, length=0.4, pulse_type=ptype)
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (11,), k
    p = x.prog
    mch = p._ch(p.man_ch)
    assert pulses_on(p, mch) == ["coupler_rabi"]
    assert np.allclose(par(p, "coupler_rabi", "gain"), d["xpts"] * G, atol=2e-5)
    assert p.get_pulse_param("coupler_rabi", "freq") == pytest.approx(5100.0, abs=1e-3)
    key = "length" if ptype == "const" else "total_length"
    assert p.get_pulse_param("coupler_rabi", key) == pytest.approx(0.4 if ptype == "const" else 0.2, abs=3e-3)
    check_swap(p, cfg)
    x.analyze()


# ==== flux sweep, cavity spectroscopy, phase sweeps, parity measurement, active-reset single shot, fast reset =======
# v1 line-code tables (phase_sweep codes: 2 qubit, 5 sideband, 6 manipulate)
CODED = [[3568.0, 2009.0, 5000.0], [5000, 15000, 2000], [0, 0.6, 0.5], [0, 0, 90], [2, 5, 6],
         ["gaussian", "flat_top", "const"], [0.035, 0.005, 0.0]]


def with_idle(x, f_ge=3568.47, f_ef=3425.28):
    x.cfg.device.qubit.f_ge_idle = [f_ge]
    x.cfg.device.qubit.f_ef_idle = [f_ef]
    return x


# ---- cavity_spectroscopy -----------------------------------------------------------------------------------------
@pytest.mark.parametrize("pulse_e, pulse_f, rf", [(False, False, False), (True, True, True)])
def test_cavity_spectroscopy(cfg, pulse_e, pulse_f, rf):
    from mmlab.experiments.single_qubit.cavity_spectroscopy import CavitySpectroscopyExperiment
    x = make(CavitySpectroscopyExperiment, cfg, respond=noisy, start=5000, step=0.5, expts=3, qubit=0,
             cavity_name="manipulate", drive_gain=3000, pulse_e=pulse_e, pulse_f=pulse_f,
             RF_modulation=[rf, 100.0, 2000, "low"])
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (3,), k
    p = x.prog
    mch, qch, fch = 3, 2, 1
    assert pulses_on(p, mch) == ["drive"]
    L = 5 * cfg.device.readout.readout_length[0]
    assert p.get_pulse_param("drive", "length") == pytest.approx(L, abs=3e-3)
    assert p.get_pulse_param("drive", "freq") == pytest.approx(5001, abs=1e-3)            # last point
    assert p.get_pulse_param("drive", "gain") == pytest.approx(3000 * G, abs=1e-6)
    assert pulses_on(p, qch) == (["pi_qubit", "pi_ef_qubit"] if pulse_f else ["pi_qubit"] if pulse_e else [])
    assert pulses_on(p, fch) == (["rf_mod"] if rf else [])
    if rf:
        assert p.get_pulse_param("rf_mod", "length") == pytest.approx(L, abs=3e-3)
        assert p.get_pulse_param("rf_mod", "gain") == pytest.approx(2000 * G, abs=1e-6)
    x.analyze(fit=False)


@pytest.mark.parametrize("bad, err", [(dict(cavity_name="storage"), "storage_in"),
                                      (dict(RF_modulation=[True, 100.0, 2000, "flux_storage"]), "flux_storage")])
def test_cavity_spectroscopy_refuses(cfg, bad, err):
    from mmlab.experiments.single_qubit.cavity_spectroscopy import CavitySpectroscopyExperiment
    e = dict(start=5000, step=0.5, expts=2, qubit=0, cavity_name="manipulate", drive_gain=3000, pulse_e=False,
             pulse_f=False, RF_modulation=[False, 100.0, 2000, "low"])
    x = make(CavitySpectroscopyExperiment, cfg, **{**e, **bad})
    with pytest.raises(Exception, match=err):
        x.acquire()


# ---- phase_sweep ------------------------------------------------------------------------------------------------
PS = dict(start=0, step=30, expts=7, advance_qubit_phase=-15, prepulse=False, pre_sweep_pulse=CODED, middlepulse=True,
          reps_middlepulse=2, mid_sweep_pulse=CODED, postpulse=True, post_sweep_pulse=CODED, normalize=False,
          ramsey_freq=0.1, checkEF=False, f0g1_cavity=0)


def test_phase_sweep(cfg):
    from mmlab.experiments.single_qubit.phase_sweep import PhaseSweepExperiment
    x = with_idle(make(PhaseSweepExperiment, cfg, respond=noisy, **PS))
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (7,), k
    assert np.allclose(d["xpts"], 30 * np.arange(7))
    p = x.prog
    qch = 2
    q = pulses_on(p, qch)
    kinds = [n if not n[0:3] in ("mid", "pos") else n.split("_")[0] for n in q]
    assert kinds == ["hpi_qubit", "pief_qubit", "mid0", "mid1", "pief_qubit", "hpi_qubit_swept", "post"]
    assert np.allclose(par(p, "hpi_qubit_swept", "phase") % 360, (-15 + 30 * np.arange(7)) % 360, atol=1e-3)
    assert p.get_pulse_param("hpi_qubit_swept", "freq") == pytest.approx(3568.47, abs=1e-3)   # f_ge_idle
    assert p.get_pulse_param("pief_qubit", "freq") == pytest.approx(3425.28, abs=1e-3)        # f_ef_idle
    assert len(pulses_on(p, 0)) == 3 and len(pulses_on(p, 3)) == 3     # sideband (code 5), manipulate (code 6)
    x.analyze(fit=False)


def test_phase_sweep_needs_idle_freqs(cfg):
    from mmlab.experiments.single_qubit.phase_sweep import PhaseSweepExperiment
    x = make(PhaseSweepExperiment, cfg, **PS)
    with pytest.raises(ValueError, match="f_ge_idle"):
        x.acquire()


def test_phase_sweep_storage_code_unmapped(cfg):
    from mmlab.experiments.single_qubit.phase_sweep import PhaseSweepExperiment
    bad = [r[:1] for r in CODED]
    bad[4] = [4]                                       # storage on phase_sweep's codes
    x = with_idle(make(PhaseSweepExperiment, cfg, **dict(PS, mid_sweep_pulse=bad)))
    with pytest.raises(Exception, match="storage_in"):
        x.acquire()


# ---- phase_sweep_averager ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("middle, piEF", [(True, True), (False, False)])
def test_phase_sweep_averager(cfg, middle, piEF):
    from mmlab.experiments.single_qubit.phase_sweep_averager import PhaseSweepAveragerExperiment
    e = dict(PS, phase_start=10, phase_step=45, expts=3, middlepulse=middle, piEF=piEF, zz_phase=7.0,
             post_prepulse_reset=True, prepulse=True, postpulse=False)
    x = with_idle(make(PhaseSweepAveragerExperiment, cfg, respond=noisy, **e))
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (3,), k
    assert np.allclose(d["xpts"], [10, 55, 100])
    p = x.prog
    vz = 7.0 * 2 if middle else 0.0
    assert p.get_pulse_param("hpi_qubit_final", "phase") % 360 == pytest.approx((180 + 100 + vz) % 360, abs=1e-3)
    q = pulses_on(p, 2)
    assert q[-1] == "hpi_qubit_final"
    assert q.count("pief_qubit") == (2 if piEF else 0)
    x.analyze(fit=False)


# ---- parity_measurement_temp ------------------------------------------------------------------------------------
@pytest.mark.parametrize("active_reset", [False, True])
def test_parity_temp(cfg, active_reset):
    from mmlab.experiments.single_qubit.parity_measurement_temp import ParityTempExperiment
    x = with_idle(make(ParityTempExperiment, cfg, respond=noisy, start=0, step=1, expts=4, parity_number=3, man_no=1,
                       active_reset=active_reset, pre_selection_reset=True, man_reset=False, storage_reset=False,
                       prepulse=True, pre_sweep_pulse=[[3568.47], [10964], [0], [0], [2], ["g"], [0.035]],
                       normalize=False, ramsey_freq=0.1, checkEF=False, f0g1_cavity=0))
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (4,), k
    nreads = 3 + 1 + (3 if active_reset else 0)
    assert d["idata"].shape == (4 * REPS * nreads,)
    p = x.prog
    q = [n for n in pulses_on(p, 2) if n.startswith("pi2_test_ram")]
    assert q == ["pi2_test_ram", "pi2_test_ram_180"] * 3
    assert p.get_pulse_param("pi2_test_ram_180", "phase") == pytest.approx(180, abs=1e-3)
    assert p.get_pulse_param("pi2_test_ram", "freq") == pytest.approx(3568.47, abs=1e-3)
    assert p.get_pulse_param("pi2_test_ram", "gain") == pytest.approx(cfg.device.qubit.pulses.hpi_ge.gain[0] * G, abs=1e-6)
    assert p.parity_wait == cfg.device.manipulate.revival_time[0]
    x.analyze(fit=False)


# ---- active_reset_single_shot -----------------------------------------------------------------------------------
@pytest.mark.parametrize("active_reset", [False, True])
def test_active_reset_single_shot(cfg, active_reset):
    from mmlab.experiments.single_qubit.active_reset_single_shot import HistogramActiveResetExperiment
    pre = [[3568.47], [10964], [0], [0], [2], ["gaussian"], [0.035]]
    x = make(HistogramActiveResetExperiment, cfg, respond=noisy, qubit=0, threshold=-30.0, active_reset=active_reset,
             prepulse=True, pre_sweep_pulse=pre, num_programs=3)
    d = x.acquire()
    n = 2 if active_reset else 1
    assert d["I"].shape == d["Q"].shape == (3, REPS * n)
    assert d["res"].shape == (3,)
    p = x.prog
    assert pulses_on(p, 2)[0].startswith("pre_")
    assert pulses_on(p, 2)[1:] == (["pi_qubit_ge"] if active_reset else [])
    asm = p.asm()
    assert ("DPORT_RD" in asm) == active_reset
    if active_reset:
        assert str(int(-30.0 * p.readout_lengths_adc[0])) in asm
    raw = p.get_raw()[0]
    assert d["res"][-1] == np.int32(raw[-1, 0, 0])
    assert np.allclose(d["I"][-1], raw[..., 0].reshape(-1) / p.readout_lengths_adc[0])


def test_active_reset_single_shot_manipulate_code(cfg):
    """active_reset_single_shot maps code 4 to the manipulate line (phase_sweep maps it to storage)."""
    from mmlab.experiments.single_qubit.active_reset_single_shot import HistogramActiveResetExperiment
    pre = [[5000.0], [2000], [0.5], [0], [4], ["const"], [0.0]]
    x = make(HistogramActiveResetExperiment, cfg, qubit=0, threshold=0.0, active_reset=False, prepulse=True,
             pre_sweep_pulse=pre, num_programs=1)
    x.acquire()
    assert len(pulses_on(x.prog, 3)) == 1


# ---- fast_reset_test --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("active_reset", [False, True])
def test_fast_reset(cfg, active_reset):
    from mmlab.experiments.single_qubit.fast_reset_test import FastResetExperiment
    x = make(FastResetExperiment, cfg, respond=noisy, start=0, step=1000, expts=5, freq=3568.47, pulse_type="gauss",
             checkEF=False, pulse_ge=False, f0g1_cavity=0, active_reset=active_reset, threshold=-30.0)
    d = x.acquire()
    n = 3 if active_reset else 1
    assert d["avgi"].shape == d["avgq"].shape == (1, n, 5)
    assert d["I"].shape == (5 * REPS * n,)
    assert np.allclose(d["xpts"], 1000 * np.arange(5))
    p = x.prog
    assert np.allclose(par(p, "pi_test", "gain"), 1000 * np.arange(5) * G, atol=1e-6)
    assert p.get_pulse_param("pi_test", "freq") == pytest.approx(3568.47, abs=1e-3)
    sig = cfg.device.qubit.pulses.pi_ge.sigma[0]
    assert p.get_pulse_param("pi_test", "total_length") == pytest.approx(4 * sig, abs=3e-3)
    assert pulses_on(p, 2) == (["pi_test", "pi_qubit_ge"] if active_reset else ["pi_test"])


@pytest.mark.parametrize("bad, match", [(dict(pulse_type="const"), "sigma_test"), (dict(f0g1_cavity=1), "QM"),
                                        (dict(sigma_test=0.0), "sigma_test")])
def test_fast_reset_v1_dead_paths(cfg, bad, match):
    from mmlab.experiments.single_qubit.fast_reset_test import FastResetExperiment
    e = dict(start=0, step=1000, expts=3, freq=3568.47, pulse_type="gauss", checkEF=False, pulse_ge=False,
             f0g1_cavity=0, active_reset=False, threshold=0.0)
    x = make(FastResetExperiment, cfg, **{**e, **bad})
    with pytest.raises(ValueError, match=match):
        x.acquire()


# ---- flux_sweep -------------------------------------------------------------------------------------------------
class RecordingSource:
    """The FluxSource calls (mmlab/station.py) the experiment may make, recorded."""

    def __init__(self):
        self.calls, self.level = [], 0.0

    def set_mode(self, mode):
        self.calls.append(("set_mode", mode))

    def set_output(self, on=True):
        self.calls.append(("set_output", on))

    def ramp_current(self, amps, sweeprate=None, channel=1):
        self.calls.append(("ramp_current", amps))
        self.level = amps

    def get_current(self):
        return self.level


RES = dict(qubit=0, pulse_e=False, pulse_f=False, pulse_cavity=False)


def test_flux_sweep_program_compiles(cfg):
    from mmlab.experiments.single_qubit.flux_sweep import FluxSweepProgram
    c = with_expt(cfg, frequency=749.5, pulse_f=False)
    p = FluxSweepProgram(SOCCFG, c)
    p.asm()
    assert pulses_on(p, 5) == ["readout"]
    assert p.get_pulse_param("readout", "freq") == pytest.approx(749.5, abs=1e-3)
    avgi, _ = p.acquire_iq(MockQickSocV2(SOCCFG))
    assert avgi[0].shape == (1,)


def test_flux_sweep_experiment_is_stubbed(cfg):
    from mmlab.experiments.single_qubit.flux_sweep import FluxSweepExperiment
    x = make(FluxSweepExperiment, cfg, start=749, step=0.1, expts=3, qubit=0)
    with pytest.raises(NotImplementedError, match="QDAC"):
        x.acquire()


def test_resonator_power_sweep(cfg):
    from mmlab.experiments.single_qubit.flux_sweep import ResonatorPowerSweepSpectroscopyExperiment
    x = make(ResonatorPowerSweepSpectroscopyExperiment, cfg, respond=noisy, start_f=749, step_f=0.25, expts_f=4,
             start_gain=500, step_gain=500, expts_gain=3, **RES)
    d = x.acquire()
    for k in ("avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (3, 4), k
    assert np.allclose(d["gainpts"], [500, 1000, 1500]) and np.allclose(d["xpts"], 749 + 0.25 * np.arange(4))
    p = x.prog
    assert p.get_pulse_param("readout", "freq") == pytest.approx(749.75, abs=1e-3)
    assert p.get_pulse_param("readout", "gain") == pytest.approx(1500 * G, abs=1e-6)
    x.analyze(fit=False)


@pytest.mark.parametrize("sweep_freq", [False, True])
def test_resonator_volt_sweep_through_station(cfg, sweep_freq):
    from mmlab.experiments.single_qubit.flux_sweep import ResonatorVoltSweepSpectroscopyExperiment
    src = RecordingSource()
    x = make(ResonatorVoltSweepSpectroscopyExperiment, cfg, respond=noisy, start_f=749, step_f=0.25, expts_f=3,
             start_volt=-1e-3, step_volt=0.5e-3, expts_volt=3, settle_s=0, frequency=750.0,
             sweep_readout_frequency=sweep_freq, **RES)
    x.station = SimpleNamespace(yoko_coupler=src)
    d = x.acquire()
    for k in ("avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (3, 3), k
    assert np.allclose(d["voltpts"], [-1e-3, -0.5e-3, 0.0])
    assert src.calls[:2] == [("set_mode", "CURR"), ("set_output", True)]
    assert [a for c, a in src.calls if c == "ramp_current"] == pytest.approx([-1e-3, -0.5e-3, 0.0, 0.0])
    assert src.level == 0.0                                       # left at 0 A, as v1
    want = 749.5 if sweep_freq else 750.0                         # v1: the program plays expt.frequency
    assert x.prog.get_pulse_param("readout", "freq") == pytest.approx(want, abs=1e-3)


def test_resonator_volt_sweep_refuses_over_limit(cfg):
    from mmlab.experiments.single_qubit.flux_sweep import ResonatorVoltSweepSpectroscopyExperiment
    src = RecordingSource()
    x = make(ResonatorVoltSweepSpectroscopyExperiment, cfg, start_f=749, step_f=0.25, expts_f=2, start_volt=1e-3,
             step_volt=0.5e-3, expts_volt=3, settle_s=0, frequency=750.0, **RES)
    x.station = SimpleNamespace(yoko_coupler=src)
    with pytest.raises(ValueError, match="1.95 mA"):
        x.acquire()
    assert src.calls == []                                        # nothing written


def test_resonator_volt_sweep_mock_yokogawa(cfg):
    """The offline station's MockYokogawa (no set_mode / set_output / get_current) also works."""
    from experiments.mock_hardware import MockYokogawa
    from mmlab.experiments.single_qubit.flux_sweep import ResonatorVoltSweepSpectroscopyExperiment
    y = MockYokogawa("yoko_coupler", "mock")
    x = make(ResonatorVoltSweepSpectroscopyExperiment, cfg, start_f=749, step_f=0.25, expts_f=2, start_volt=0.5e-3,
             step_volt=0.5e-3, expts_volt=2, settle_s=0, frequency=750.0, **RES)
    x.station = SimpleNamespace(yoko_coupler=y)
    x.acquire()
    assert y._current == 0.0


# ==== randomized benchmarking =======================================================================================
# ---- randomized benchmarking (rb_BSgate, rb_BSgate_postselection[_storage], rb_ziqian) ------------------------------
BS_PARA = [1422.66, 10000, 1.1321820731541319, 0.005]
RB_PS = dict(single_shot_bef_expt=False, singleshot_reps=20, span=1000, active_reset=False, man_reset=True,
             storage_reset=True, threshold=None, readout_per_round=1, rb_active_reset=False, rb_man_reset=True,
             rb_storage_reset=True, rb_reps=12, gates_per_wait=100000, parity_meas=True, reset_qubit_after_parity=False,
             reset_qubit_via_active_reset_after_first_meas=False, variations=2, rb_depth=3, IRB_gate_no=-1,
             postselection_delay=2.0, bs_repeat=1, sync=False, setup=False, bs_para=BS_PARA, prepulse=False,
             postpulse=False, f0g1_offset=0, pre_sweep_pulse=[[None]], ram_prepulse=[False, 6, [1], 1],
             ram_prepulse_strs=None)


def _bs_count(running_list, repeat=1):
    from mmlab.experiments.single_qubit._rb import BS_GATES
    return repeat * sum(BS_GATES[g][1] for g in running_list if g in BS_GATES)


def _bs_phases(prog):
    """Phases (deg mod 360) of the beam-splitter pulses in play order (the program's own _bs_pulses table)."""
    by_name = {n: ph for ph, n in prog._bs_pulses.items()}
    return [by_name[n] for n in pulses_on(prog, prog._ch(prog.bs_ch)) if n in by_name]


def _expected_bs_phases(running_list, repeat=1):
    from mmlab.experiments.single_qubit._rb import BS_GATES
    out = []
    for g in running_list:
        if g in BS_GATES:
            ph, n = BS_GATES[g]
            out += [ph % 360] * (n * repeat)
    return out


@pytest.mark.parametrize("parity_meas, rb_active_reset, via_reset, single_shot",
                         [(True, False, False, False), (False, True, False, True), (True, False, True, False)])
def test_rb_bs_postselection(cfg, parity_meas, rb_active_reset, via_reset, single_shot):
    from mmlab.experiments.single_qubit.rb_BSgate_postselection import SingleBeamSplitterRBPostSelection
    x = make(SingleBeamSplitterRBPostSelection, cfg, respond=noisy,
             **dict(RB_PS, parity_meas=parity_meas, rb_active_reset=rb_active_reset,
                    reset_qubit_via_active_reset_after_first_meas=via_reset, single_shot_bef_expt=single_shot,
                    bs_repeat=2))
    d = x.acquire()
    read_num = 5 if rb_active_reset else 2
    assert len(d["Idata"]) == len(d["Qdata"]) == 2                     # variations x one prepulse string
    for a in d["Idata"] + d["Qdata"]:
        assert a.shape == (read_num, 12)
    assert len(d["sequences"]) == 2 and len({len(s) for s in d["sequences"]}) == 1
    if single_shot:
        assert d["Ig"].shape == d["Ie"].shape == (20,)
        assert "fids" in d and len(d["thresholds"]) >= 1
    p = x.prog
    rl = x.cfg.expt.running_list
    bs = _expected_bs_phases(rl, 2) + [0, 0]                           # the gates, then Bob's two BS pulses
    assert _bs_phases(p) == bs
    assert p.pulses[next(iter(p._bs_pulses.values()))].gen_chs == [p._ch(p.flux_high_ch)]   # 1422 MHz: flux_high
    name = next(iter(p._bs_pulses.values()))
    assert p.get_pulse_param(name, "freq") == pytest.approx(BS_PARA[0], abs=1e-3)
    assert p.get_pulse_param(name, "gain") == pytest.approx(BS_PARA[1] * G, abs=1e-6)
    assert p.get_pulse_param(name, "length") == pytest.approx(BS_PARA[2], abs=3e-3)
    assert p.get_pulse_param(name, "total_length") == pytest.approx(BS_PARA[2] + 6 * BS_PARA[3], abs=5e-3)


def test_rb_bs_postselection_v1_dead_ram_prepulse(cfg):
    from mmlab.experiments.single_qubit.rb_BSgate_postselection import SingleBeamSplitterRBPostSelection
    x = make(SingleBeamSplitterRBPostSelection, cfg, **dict(RB_PS, ram_prepulse=[True, 2, [1], 1]))
    with pytest.raises(NotImplementedError, match="soccfg"):
        x.acquire()


def test_rb_bs_postselection_prepulse_strings(cfg):
    """Gate-based RAM prepulse strings: one program per string per variation; the prepulse plays (storage swaps)."""
    from mmlab.experiments.single_qubit.rb_BSgate_postselection import SingleBeamSplitterRBPostSelection
    strs = [[["qubit", "ge", "pi", 0]], [["qubit", "ge", "hpi", 0]]]
    x = make(SingleBeamSplitterRBPostSelection, cfg, respond=noisy,
             **dict(RB_PS, prepulse=True, ram_prepulse_strs=strs, variations=1))
    d = x.acquire()
    assert len(d["Idata"]) == 2 and d["Idata"][0].shape == (2, 12)
    p = x.prog
    qch = p._ch(p.qubit_chs)
    # last string's hpi, then ge, ef pi (photon prep), then the two parity pi/2 (Alice, Bob)
    assert len(pulses_on(p, qch)) == 1 + 2 + 2 * 2


# ---- rb_BSgate_postselection_storage ----------------------------------------------------------------------------
RB_ST = dict(RB_PS, single_shot_bef_expt=True, post_selection_pulse=[[2009.01], [15000], [0.63], [0], [0],
                                                                     ["flat_top"], [0.005]],
             prepulse=True, gate_based=False, pre_sweep_pulse=[[3568.47], [10964], [0], [0], [2], ["g"], [0.035]],
             postpulse=True, post_sweep_pulse=[[3568.47], [5000], [0], [0], [2], ["g"], [0.035]])


def test_rb_bs_postselection_storage(cfg):
    from mmlab.experiments.single_qubit.rb_BSgate_postselection_storage import SingleBeamSplitterRBPostSelection
    x = make(SingleBeamSplitterRBPostSelection, cfg, respond=noisy, **RB_ST)
    d = x.acquire()
    assert d["Ig"].shape == d["Ie"].shape == (20,)
    assert len(d["Idata"]) == 2 and all(a.shape == (2, 12) for a in d["Idata"] + d["Qdata"])
    p = x.prog
    assert _bs_phases(p) == _expected_bs_phases(x.cfg.expt.running_list)
    name = next(iter(p._bs_pulses.values()))
    assert p.get_pulse_param(name, "total_length") == pytest.approx(BS_PARA[2] + 4 * BS_PARA[3], abs=5e-3)  # v1: 4 sigma
    sch, qch = p._ch(p.f0g1_ch), p._ch(p.qubit_chs)
    assert len(pulses_on(p, sch)) == 1                                  # the post-selection pulse
    assert len(pulses_on(p, qch)) == 2                                  # pre and post pulse


def test_rb_bs_postselection_storage_active_reset(cfg):
    from mmlab.experiments.single_qubit.rb_BSgate_postselection_storage import SingleBeamSplitterRBPostSelection
    x = make(SingleBeamSplitterRBPostSelection, cfg, **dict(RB_ST, rb_active_reset=True))
    with pytest.raises(NotImplementedError, match="rb_active_reset"):
        x.acquire()


# ---- rb_BSgate (first version, own pulse-table channel codes) ---------------------------------------------------
RB_OLD = dict(qubit=0, singleshot_reps=20, active_reset=False, span=60, variations=2, rb_depth=4, IRB_gate_no=-1,
              bs_para=[1053.42, 7500, 0.978002, 0.005], prepulse=True, postpulse=True, f0g1_offset=0,
              pre_sweep_pulse=[[3568.19, 3425.55, 2006.72], [9653, 7575, 15000], [0, 0, 0.6169], [0, 0, 0], [2, 2, 5],
                               ["gaussian", "gaussian", "flat_top"], [0.035, 0.035, 0.005]],
              post_sweep_pulse=[[3568.19, 3568.19, 3568.19], [4930, 0, 4930], [0, 1.6094, 0], [0, 0, 0], [2, 2, 2],
                                ["gaussian", "const", "gaussian"], [0.035, 0.0, 0.035]])


def test_rb_bs_old(cfg):
    from mmlab.experiments.single_qubit.rb_BSgate import SingleBeamSplitterRB
    x = make(SingleBeamSplitterRB, cfg, respond=noisy, **RB_OLD)
    d = x.acquire()
    assert d["Ig"].shape == d["Ie"].shape == (20,)
    assert len(d["fids"]) >= 1 and np.isfinite(d["angle"])
    assert len(d["Idata"]) == 2 and all(a.shape == (REPS,) for a in d["Idata"] + d["Qdata"])
    p = x.prog
    by_name = {n: ph for ph, n in p.bs_names.items()}
    played = [by_name[n] for n in pulses_on(p, p.bs_ch) if n in by_name]
    from mmlab.experiments.single_qubit._rb import BS_GATES
    want = [BS_GATES[g][0] for g in x.cfg.expt.running_list if g in BS_GATES for _ in range(BS_GATES[g][1])]
    assert played == want
    assert p.bs_ch == p._ch(p.flux_high_ch)
    n = p.bs_names[90]
    assert p.get_pulse_param(n, "phase") == pytest.approx(90, abs=1e-3)
    assert p.get_pulse_param(p.bs_names[-90], "phase") == pytest.approx(270, abs=1e-3)
    assert p.get_pulse_param(n, "total_length") == pytest.approx(0.978002 + 4 * 0.005, abs=5e-3)
    assert p.get_pulse_param(n, "gain") == pytest.approx(7500 * G, abs=1e-6)
    qch, sch = p._ch(p.qubit_chs), p._ch(p.f0g1_ch)
    q_pulses = [m for m in pulses_on(p, qch) if m.startswith(("pre", "post"))]
    assert len(q_pulses) == 2 + 3                                      # code 2 rows: pre ge, ef; post three
    assert len([m for m in pulses_on(p, sch) if m.startswith("pre")]) == 1   # code 5: sideband f0-g1
    const = [m for m in q_pulses if m.startswith("post")][1]
    assert p.get_pulse_param(const, "length") == pytest.approx(1.6094, abs=3e-3)   # 'const' row: v1 plays a pulse


def test_rb_bs_old_code_mapping(cfg):
    """v1 codes: 3 is flux_high and 4 manipulate (not gens 3 and 4); 6 storage_in has no port on the v2 image."""
    from mmlab.experiments.single_qubit.rb_BSgate import SingleBeamSplitterRB
    from mmlab.hw import Unmapped
    row = [[5000], [1000], [0.1], [0], [4], ["const"], [0.0]]
    x = make(SingleBeamSplitterRB, cfg, respond=noisy, **dict(RB_OLD, pre_sweep_pulse=row, postpulse=False,
                                                                variations=1))
    x.acquire()
    p = x.prog
    assert len([m for m in pulses_on(p, p._ch(p.man_ch)) if m.startswith("pre")]) == 1
    for code, err in ((6, Unmapped), (7, ValueError)):
        x = make(SingleBeamSplitterRB, cfg, **dict(RB_OLD, pre_sweep_pulse=[r if i != 4 else [code]
                                                                             for i, r in enumerate(row)],
                                                   postpulse=False, variations=1))
        with pytest.raises(err):
            x.acquire()


def test_rb_bs_old_active_reset(cfg):
    from mmlab.experiments.single_qubit.rb_BSgate import SingleBeamSplitterRB
    x = make(SingleBeamSplitterRB, cfg, **dict(RB_OLD, active_reset=True))
    with pytest.raises(NotImplementedError, match="active_reset"):
        x.acquire()


# ---- rb_ziqian (qubit RB) ---------------------------------------------------------------------------------------
RB_Q = dict(singleshot_reps=20, span=1000, active_reset=False, man_reset=True, storage_reset=True, threshold=-40,
            rb_reps=12, variations=2, rb_depth=5, IRB_gate_no=-1, rb_active_reset=False, prepulse=False,
            postpulse=False, f0g1_offset=0)


def test_rb_ziqian(cfg):
    from mmlab.experiments.single_qubit.rb_ziqian import GE_GATES, SingleRB
    x = make(SingleRB, cfg, respond=noisy, **RB_Q)
    d = x.acquire()
    assert d["Ig"].shape == (20,) and len(d["thresholds"]) >= 1
    assert len(d["Idata"]) == 2 and all(a.shape == (1, 12) for a in d["Idata"] + d["Qdata"])
    p = x.prog
    qch = p._ch(p.qubit_chs)
    names = pulses_on(p, qch)
    rl = x.cfg.expt.running_list
    n_gate = sum(GE_GATES[g][1] for g in rl if g in GE_GATES)
    assert len(names) == n_gate + 2                                    # + the parity pi/2 pair
    phases = [p.get_pulse_param(n, "phase") for n in names[:n_gate]]
    want = [GE_GATES[g][0] % 360 for g in rl if g in GE_GATES for _ in range(GE_GATES[g][1])]
    assert np.allclose(phases, want, atol=1e-3)
    for n in names[:n_gate]:
        assert p.get_pulse_param(n, "gain") == pytest.approx(cfg.device.qubit.pulses.hpi_ge.gain[0] * G, abs=1e-6)
        assert p.get_pulse_param(n, "freq") == pytest.approx(cfg.device.qubit.f_ge[0], abs=1e-3)


def test_rb_ziqian_pre_post_pulses(cfg):
    """v1: the pre table (custom_pulse_with_preloaded_wfm) before every gate but the first, each advancing the virtual Z
    by f0g1_offset; the post table after every gate."""
    from mmlab.experiments.single_qubit.rb_ziqian import GE_GATES, SingleRB
    x = make(SingleRB, cfg, respond=noisy, **dict(RB_Q, prepulse=True, postpulse=True, f0g1_offset=30.0, variations=1, gate_based=True,
                                                  pre_sweep_pulse=[["qubit", "ef", "pi", 0]],
                                                  post_sweep_pulse=[["qubit", "ge", "hpi", 0]]))
    d = x.acquire()
    assert len(d["Idata"]) == 1 and d["Idata"][0].shape == (1, 12)
    p = x.prog
    qch = p._ch(p.qubit_chs)
    names = pulses_on(p, qch)
    rl = list(x.cfg.expt.running_list)
    pre = [n for n in names if n.startswith("rb_pre")]
    post = [n for n in names if n.startswith("rb_post")]
    assert len(pre) == len(rl) - 1 and len(post) == len(rl)
    for n in pre:
        assert p.get_pulse_param(n, "freq") == pytest.approx(cfg.device.qubit.f_ef[0], abs=1e-3)
        assert p.get_pulse_param(n, "gain") == pytest.approx(cfg.device.qubit.pulses.pi_ef.gain[0] * G, abs=1e-6)
    gates = [n for n in names if n.startswith("hpi_qubit_ge_ph")]
    want = [(GE_GATES[g][0] + 30.0 * k) % 360 for k, g in enumerate(rl) if g in GE_GATES for _ in range(GE_GATES[g][1])]
    assert np.allclose([p.get_pulse_param(n, "phase") for n in gates[:len(want)]], want, atol=1e-3)
    # order: gate k's pulses come after pre table k and before post table k
    seq = ["pre" if n.startswith("rb_pre") else "post" if n.startswith("rb_post") else "g" for n in names
           if n.startswith(("rb_pre", "rb_post", "hpi_qubit_ge_ph"))]
    exp = []
    for k, g in enumerate(rl):
        exp += (["pre"] if k else []) + ["g"] * (GE_GATES[g][1] if g in GE_GATES else 0) + ["post"]
    assert seq[:len(exp)] == exp


@pytest.mark.parametrize("bad, match", [(dict(rb_active_reset=True), "rb_active_reset")])
def test_rb_ziqian_not_ported(cfg, bad, match):
    from mmlab.experiments.single_qubit.rb_ziqian import SingleRB
    x = make(SingleRB, cfg, **dict(RB_Q, **bad))
    with pytest.raises(NotImplementedError, match=match):
        x.acquire()


def test_rb_bs_postselection_yaml_none_string(cfg):
    """Kept from v1: ram_prepulse_strs 'None' (YAML string) is iterated per character, four runs per variation."""
    from mmlab.experiments.single_qubit.rb_BSgate_postselection import SingleBeamSplitterRBPostSelection
    x = make(SingleBeamSplitterRBPostSelection, cfg, respond=noisy, **dict(RB_PS, ram_prepulse_strs="None",
                                                                           variations=1))
    d = x.acquire()
    assert len(d["Idata"]) == 4 and len(d["sequences"]) == 1


# ==== Stark, CPMG, displacement, ND spectroscopy, DAC code toggle, single-shot gain sweep ===========================
# ---- t2_cavity_mode_stark / _always_on / pulse_probe_f0g1_spectroscopy_stark ---------------------------------------
COUPLER_PULSE = [[944.25], [1000], [0.316677658], [0], [1], ["flat_top"], [0.005]]
STARK = dict(start=1.0, step=0.5, expts=3, ramsey_freq=1.0, storage_mode_idx=2, man_mode_idx=1, man_mode_no=1,
             drive_freq=4900.0, drive_gain=3001, rise_time=0.1, coupler_pulse=COUPLER_PULSE, prepulse=False,
             postpulse=False, active_reset=False)


def stark_pulses(p, ch):
    return [n for n in pulses_on(p, ch) if n.startswith("stark_drive")]


@pytest.mark.parametrize("mode, echoes", [("manipulate", 0), ("storage", 1), ("coupler", 0)])
def test_cavity_mode_stark(cfg, mode, echoes):
    from mmlab.experiments.single_qubit.t2_cavity_mode_stark import CavityModeStarkExperiment
    x = make(CavityModeStarkExperiment, cfg, respond=noisy, mode=mode, echoes=echoes, **STARK)
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (3,), k
    assert d["idata"].shape == (3, REPS) and d["qdata"].shape == (3, REPS)
    assert np.allclose(d["xpts"], 1.0 + 0.5 * np.arange(3))
    p = x.prog                                                   # the last point: wait 2.0 us
    mch = p._ch(p.man_ch)
    assert mch == 3
    flat = 2.0 / (1 + echoes) - 2 * 0.1
    cyc = int(round(flat * 399.36))
    assert stark_pulses(p, mch) == ["stark_drive_rise", f"stark_drive_const{cyc}", "stark_drive_fall"] * (1 + echoes)
    assert p.get_pulse_param(f"stark_drive_const{cyc}", "length") == pytest.approx(flat, abs=3e-3)
    assert p.get_pulse_param(f"stark_drive_const{cyc}", "gain") == pytest.approx(1500 * G, abs=1e-6)   # gain // 2
    assert p.get_pulse_param("stark_drive_rise", "gain") == pytest.approx(3001 * G, abs=1e-6)
    assert p.get_pulse_param("stark_drive_rise", "freq") == pytest.approx(4900.0, abs=1e-3)
    assert p.get_pulse_param("stark_drive_rise", "total_length") == pytest.approx(0.1, abs=3e-3)
    # the second Ramsey half: the first half's table at ramsey_phase
    assert p.second_half_pulse[3] == [pytest.approx((360 * 1.0 * 2.0) % 360)] * len(p.second_half_pulse[3])
    assert [r for r in p.second_half_pulse[:3]] == [r for r in p.first_half_pulse[:3]]
    x.analyze(fit=False)


def test_cavity_mode_stark_guard(cfg):
    from mmlab.experiments.single_qubit.t2_cavity_mode_stark import CavityModeStarkExperiment
    x = make(CavityModeStarkExperiment, cfg, mode="manipulate", echoes=1, **dict(STARK, start=0.3))
    with pytest.raises(AssertionError, match="rise_time"):
        x.acquire()


def test_long_drive_chunks(cfg):
    """v1 _long_pulse_chunk_cycles: near-equal chunks under 65000 cycles; under 3 cycles refused."""
    from mmlab.experiments.single_qubit.t2_cavity_mode_stark import CavityModeStarkProgram
    c = with_expt(cfg, mode="manipulate", echoes=0, wait_time=1.0, ramsey_phase=0, **STARK)
    p = CavityModeStarkProgram(SOCCFG, c)
    assert p._long_pulse_chunk_cycles(p.stark, 400.0) == [53248, 53248, 53248]                # 159744 cycles at 399.36 MHz
    assert p._long_pulse_chunk_cycles(p.stark, 0.0) == []
    with pytest.raises(ValueError, match="minimum of 3"):  # base: "below QICK minimum of 3"
        p._long_pulse_chunk_cycles(p.stark, 0.004)


@pytest.mark.parametrize("mode", ["manipulate", "coupler"])
def test_cavity_mode_stark_always_on(cfg, mode):
    from mmlab.experiments.single_qubit.t2_cavity_mode_stark_always_on import CavityModeStarkAlwaysOnExperiment
    x = make(CavityModeStarkAlwaysOnExperiment, cfg, respond=noisy, mode=mode, echoes=0, f0g1_freq=2009.5,
             **STARK)
    f0g1_before = cfg.device.multiphoton["pi"]["fn-gn+1"]["frequency"][0]
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (3,), k
    assert d["idata"].shape == (3, REPS)
    p = x.prog
    hold = x.cfg.expt.drive_hold_time
    b = p.hold_time_breakdown
    assert hold == pytest.approx(p.drive_hold_us)
    assert hold >= b["est_min"]
    mch = p._ch(p.man_ch)
    names = stark_pulses(p, mch)
    assert names[0] == "stark_drive_rise" and names[-1] == "stark_drive_fall"
    total = sum(p.get_pulse_param(n, "length") for n in names[1:-1])
    assert total == pytest.approx(hold, abs=5e-3)
    # the plateau was taken out of the syncs (v1 set_timestamp(0)): parked at its end relative to its start
    p.asm()
    ts = p._park["ts"]
    assert float(getattr(ts, "start", ts)) == pytest.approx(hold, abs=5e-3)
    # the f0g1 override is undone after the tables are built (v1 try/finally)
    assert x.cfg.device.multiphoton["pi"]["fn-gn+1"]["frequency"][0] == f0g1_before
    x.analyze(fit=False)


def test_pulse_probe_f0g1_stark(cfg):
    from mmlab.experiments.single_qubit.pulse_probe_f0g1_spectroscopy_stark import \
        PulseProbeF0g1StarkAlwaysOnExperiment
    x = make(PulseProbeF0g1StarkAlwaysOnExperiment, cfg, respond=noisy, start=2000.0, step=0.5, expts=11, gain=8000,
             length=2.0, qubit_f=True, prepulse=False, drive_freq=4900.0, drive_gain=3000, rise_time=0.1)
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (11,), k
    p = x.prog
    sch, qch, mch = p._ch(p.f0g1_ch), p._ch(p.qubit_chs), p._ch(p.man_ch)
    assert pulses_on(p, sch) == ["f0g1_probe"]
    assert np.allclose(par(p, "f0g1_probe", "freq"), d["xpts"], atol=1e-3)
    assert p.get_pulse_param("f0g1_probe", "gain") == pytest.approx(8000 * G, abs=1e-6)
    assert p.get_pulse_param("f0g1_probe", "length") == pytest.approx(2.0, abs=3e-3)
    assert pulses_on(p, qch) == ["pi_qubit_ge", "pi_qubit_ef"]
    names = stark_pulses(p, mch)
    assert names[0] == "stark_drive_rise" and names[-1] == "stark_drive_fall"
    est = 1.0 + 0 + 4 * (cfg.device.qubit.pulses.pi_ge.sigma[0] + cfg.device.qubit.pulses.pi_ef.sigma[0]) + 2.0 + \
        0.05 + cfg.device.readout.readout_length[0] + 1.0
    assert p.drive_hold_us == pytest.approx(est + 5.0)
    x.analyze(fit=False)


# ---- t2_ramsey_cpmg --------------------------------------------------------------------------------------------
CPMG = dict(start=0.4, step=0.2, expts=6, ramsey_freq=0.5, user_defined_freq=[False], active_reset=False)


def v1_gen_wait(t, step, n, v1=True):
    """v1 wait: us2cycles(t, gen_ch=qubit) 399.36 MHz cycles, waited as 430.08 MHz tProc cycles; v2 step snapped."""
    if v1:
        t, step = round(t * 399.36) / V1_TPROC_MHZ, round(step * 399.36) / V1_TPROC_MHZ
    return v2_wait_plain(t, step, n)


@pytest.mark.parametrize("echoes, checkEF, v1clock", [(0, False, True), (2, False, True), (3, True, False)])
def test_ramsey_cpmg(cfg, echoes, checkEF, v1clock):
    from mmlab.experiments.single_qubit.t2_ramsey_cpmg import RamseyCPMGExperiment
    x = make(RamseyCPMGExperiment, cfg, respond=noisy, echoes=echoes, checkEF=checkEF,
             ramsey_v1_wait_clock=v1clock, **CPMG)
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (6,), k
    assert np.allclose(d["xpts"], 0.4 + 0.2 * np.arange(6))
    p = x.prog
    qch = p._ch(p.qubit_chs)
    q = cfg.device.qubit
    N = max(echoes, 1)
    end = v1_gen_wait(0.4 / (2 * N), 0.2 / (2 * N), 6, v1clock) if echoes else v1_gen_wait(0.4, 0.2, 6, v1clock)
    assert np.allclose(p.get_time_param("wait", "t", as_array=True), end, atol=1e-6)
    if echoes >= 2:
        mid = v1_gen_wait(0.4 / N, 0.2 / N, 6, v1clock)
        assert np.allclose(p.get_time_param("wait_echo0", "t", as_array=True), mid, atol=1e-6)
    if echoes:
        assert np.allclose(p.get_time_param(f"wait_echo{echoes - 1}", "t", as_array=True), end, atol=1e-6)
    pulses = pulses_on(p, qch)
    wrap = ["pi_qubit_ge"] if checkEF else []
    assert pulses == wrap + ["pi2_test_ram"] + ["cpmg_pi"] * echoes + ["pi2_test_ram_2"] + wrap
    assert np.allclose(par(p, "pi2_test_ram_2", "phase"), (360 * 0.5 * 0.2 * np.arange(6)) % 360, atol=1e-3)
    f = q.f_ef[0] if checkEF else q.f_ge[0]
    assert p.get_pulse_param("pi2_test_ram", "freq") == pytest.approx(f, abs=1e-3)
    if echoes:
        pi = q.pulses.pi_ef if checkEF else q.pulses.pi_ge
        assert p.get_pulse_param("cpmg_pi", "phase") == pytest.approx(90, abs=1e-3)
        assert p.get_pulse_param("cpmg_pi", "gain") == pytest.approx(pi.gain[0] * G, abs=1e-6)
        assert p.get_pulse_param("cpmg_pi", "total_length") == pytest.approx(4 * pi.sigma[0], abs=3e-3)
    x.analyze(fit=False)


def test_ramsey_cpmg_user_defined(cfg):
    from mmlab.experiments.single_qubit.t2_ramsey_cpmg import RamseyCPMGExperiment
    x = make(RamseyCPMGExperiment, cfg, respond=noisy, echoes=1, **dict(CPMG, user_defined_freq=[True, 3500.0,
                                                                                                    2000, 0.03]))
    x.acquire()
    p = x.prog
    assert p.get_pulse_param("cpmg_pi", "freq") == pytest.approx(3500.0, abs=1e-3)
    assert p.get_pulse_param("cpmg_pi", "gain") == pytest.approx(4000 * G, abs=1e-6)     # 2x the pi/2 gain
    assert p.get_pulse_param("cpmg_pi", "total_length") == pytest.approx(0.12, abs=3e-3)


# ---- single_shot_gain_sweep -----------------------------------------------------------------------------------------
def test_single_shot_gain_sweep(cfg):
    from mmlab.experiments.single_qubit.single_shot_gain_sweep import SingleShotGainSweepExperiment
    x = make(SingleShotGainSweepExperiment, cfg, respond=noisy, gain_start=1000, gain_stop=5000, gain_npts=3,
             check_f=False, active_reset=False, prepulse=False, gate_based=False, readout_freq=7000.5)
    d = x.acquire()
    for k in ("xpts", "fids", "contrast", "thresholds", "angle"):
        assert d[k].shape == (3,), k
    assert np.allclose(d["xpts"], [1000, 3000, 5000])
    p = x.prog
    assert p.get_pulse_param("readout", "gain") == pytest.approx(5000 * G, abs=1e-6)
    assert p.get_pulse_param("readout", "freq") == pytest.approx(7000.5, abs=1e-3)
    assert pulses_on(p, p._ch(p.qubit_chs)) == ["pi_qubit_ge"]                      # the last state is e
    x.analyze()


# ---- pulse_probe_spectroscopy_nd ------------------------------------------------------------------------------------
def test_pulse_probe_spectroscopy_nd(cfg):
    from mmlab.experiments.single_qubit.pulse_probe_spectroscopy_nd import PulseProbeSpectroscopyNDExperiment
    x = make(PulseProbeSpectroscopyNDExperiment, cfg, respond=noisy, start=3560.0, step=0.2, expts=21, length=1.0,
             gain=500, sigma=0.02)
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (21,), k
    p = x.prog
    qch = p._ch(p.qubit_chs)
    assert pulses_on(p, qch) == ["probe_nd"]
    assert np.allclose(par(p, "probe_nd", "freq"), d["xpts"], atol=1e-3)
    assert p.get_pulse_param("probe_nd", "length") == pytest.approx(1.0, abs=3e-3)
    assert p.get_pulse_param("probe_nd", "total_length") == pytest.approx(1.08, abs=5e-3)
    assert p.get_pulse_param("probe_nd", "gain") == pytest.approx(500 * G, abs=1e-6)
    x.analyze(fit=False)


# ---- dac_code_toggle ------------------------------------------------------------------------------------------------
def test_dac_code_toggle(cfg):
    from mmlab.experiments.single_qubit.dac_code_toggle import DacCodeToggleExperiment, DacCodeToggleProgram
    wfs = [dict(kind="zero", label="g"), dict(kind="pi", label="e"),
           dict(kind="toggle", lo=-1, hi=0, t_on_us=1.0, label="0/-1"),
           dict(kind="baseline", base=100, t_on_us=1.0, ramp_us=0.1, label="base100")]
    x = make(DacCodeToggleExperiment, cfg, respond=noisy, waveforms=wfs)
    d = x.acquire()
    assert d["avgi"].shape == (4,) and d["avgq"].shape == (4,)
    assert "wf" not in x.cfg.expt
    x.analyze()
    assert d["p_e"].shape == (4,)
    # the toggle program: input mode, gain register 32767, the v1 envelope
    c = with_expt(cfg, waveforms=wfs, wf=wfs[2])
    p = DacCodeToggleProgram(SOCCFG, c)
    qch = p.qch
    assert pulses_on(p, qch) == ["wf"]
    wave = p._get_wave(p.pulses["wf"].waveforms[0]) if isinstance(p.pulses["wf"].waveforms[0], str) \
        else p.pulses["wf"].waveforms[0]
    assert wave.gain == 32767
    assert wave.conf & 0b11 == 2                                                    # outsel 'input'
    assert set(p.declared_gens if hasattr(p, "declared_gens") else []) <= {p.res_ch, qch}
    p2 = DacCodeToggleProgram(SOCCFG, with_expt(cfg, waveforms=wfs, wf=wfs[1]))
    assert p2.get_pulse_param("pi_ge", "gain") == pytest.approx(cfg.device.qubit.pulses.pi_ge.gain[0] * G, abs=1e-6)


# ---- t2_cavity_displacement -----------------------------------------------------------------------------------------
DISP = dict(start=0.5, step=0.25, expts=5, ramsey_freq=-0.8, disp_freq=4980.0, disp_gain=2500, disp_sigma=0.05,
            prepulse=False, postpulse=False, active_reset=False)


@pytest.mark.parametrize("channel, length", [("man", 0), ("man", 0.4), ("flux_low", 0.4)])
def test_cavity_displacement_ramsey(cfg, channel, length):
    from mmlab.experiments.single_qubit.t2_cavity_displacement import CavityDisplacementRamseyExperiment
    x = make(CavityDisplacementRamseyExperiment, cfg, respond=noisy, channel=channel, disp_length=length,
             prep_e_first=True, **DISP)
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (5,), k
    assert d["idata"].shape == (5 * REPS,)
    p = x.prog
    ch = p.disp_ch
    assert ch == {"man": 3, "flux_low": 1}[channel]
    assert pulses_on(p, ch) == ["disp_1", "disp_2"]
    assert np.allclose(p.get_time_param("wait", "t", as_array=True),
                       v2_wait_plain(round(0.5 * V1_TPROC_MHZ) / V1_TPROC_MHZ,
                                     round(0.25 * V1_TPROC_MHZ) / V1_TPROC_MHZ, 5), atol=1e-6)
    step = -((360 * 0.8 * 0.25) % 360)
    assert np.allclose(np.mod(par(p, "disp_2", "phase"), 360), np.mod(step * np.arange(5), 360), atol=1e-3)
    assert p.get_pulse_param("disp_1", "phase") == pytest.approx(0)
    assert p.get_pulse_param("disp_1", "gain") == pytest.approx(2500 * G, abs=1e-6)
    want = 0.2 + length                                                 # 4 sigma (+ plateau)
    assert p.get_pulse_param("disp_1", "total_length") == pytest.approx(want, abs=5e-3)
    qch = p._ch(p.qubit_chs)
    assert pulses_on(p, qch)[-1] == "slow_pi_ge"
    sp = cfg.device.qubit.pulses.slow_pi_ge
    assert p.get_pulse_param("slow_pi_ge", "length") == pytest.approx(sp.length[0], abs=3e-3)
    x.analyze(fit=False)


def test_cavity_displacement_storage_unmapped(cfg):
    from mmlab.experiments.single_qubit.t2_cavity_displacement import CavityDisplacementRamseyExperiment
    from mmlab.hw import Unmapped
    x = make(CavityDisplacementRamseyExperiment, cfg, channel="storage", disp_length=0, **DISP)
    with pytest.raises(Unmapped):
        x.acquire()


def test_cavity_displacement_gain_sweep(cfg):
    from mmlab.experiments.single_qubit.t2_cavity_displacement import CavityDisplacementGainSweepExperiment
    x = make(CavityDisplacementGainSweepExperiment, cfg, respond=noisy, channel="man", disp_length=0,
             gain_start=1000, gain_step=500, gain_expts=3, do_g_and_e=True, **DISP)
    d = x.acquire()
    assert np.allclose(d["gain_list"], [1000, 1500, 2000])
    for k in ("xpts", "g_avgi", "g_avgq", "g_amps", "g_phases", "e_avgi", "e_avgq", "e_amps", "e_phases"):
        assert d[k].shape == (3, 5), k
    p = x.prog                                                          # last: gain 2000, qubit prepared in e
    assert p.get_pulse_param("disp_1", "gain") == pytest.approx(2000 * G, abs=1e-6)
    assert "disp_gain" in x.cfg.expt and x.cfg.expt.disp_gain == 2500   # v1: the copy is changed, not self.cfg


# ---- acstarkshift_spectroscopy --------------------------------------------------------------------------------------
ACSTARK = dict(qubit=0, start_f=3560.0, step_f=0.5, expts_f=11, start_gain=0, step_gain=1000, expts_gain=3,
               pump_params=dict(ch=[3], type=["full"], mixer_freq=[0], nyquist=[2]), pump_freq=5000.0,
               pump_length=2.0, qubit_gain=300, qubit_length=1.0)


@pytest.mark.parametrize("v1clock", [True, False])
def test_acstark(cfg, v1clock):
    from mmlab.experiments.single_qubit.acstarkshift_spectroscopy import ACStarkShiftPulseProbeExperiment
    x = make(ACStarkShiftPulseProbeExperiment, cfg, respond=noisy, acstark_v1_offset_clock=v1clock, **ACSTARK)
    d = x.acquire()
    assert d["freqpts"].shape == (11,) and d["gainpts"].shape == (3,)
    for k in ("avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (3, 11), k
    p = x.prog
    assert p.pump_ch == 3 and p.qubit_ch == 2
    assert pulses_on(p, 3) == ["pump"] and pulses_on(p, 2) == ["probe"]
    assert p.get_pulse_param("pump", "gain") == pytest.approx(2000 * G, abs=1e-6)
    assert p.get_pulse_param("pump", "length") == pytest.approx(2.0, abs=3e-3)
    assert np.allclose(par(p, "probe", "freq"), d["freqpts"], atol=1e-3)
    want = (round(2.0 * 399.36) - round(1.0 * 399.36)) / V1_TPROC_MHZ if v1clock else 1.0
    assert p.probe_t == pytest.approx(want)
    x.display()


def test_acstark_unmapped_pump(cfg):
    from mmlab.experiments.single_qubit.acstarkshift_spectroscopy import ACStarkShiftPulseProbeExperiment
    from mmlab.hw import Unmapped
    x = make(ACStarkShiftPulseProbeExperiment, cfg,
             **dict(ACSTARK, pump_params=dict(ch=[6], type=["mux4"], mixer_freq=[0], nyquist=[1])))
    with pytest.raises(Unmapped, match="DAC 00"):
        x.acquire()


# ==== amplitude Rabi ef / f0g1, RF flux modulation, DRAG, cavity2qubit, prepulse spectroscopy, ToF ==================
# ---- small modules: amplitude_rabi_ef, amplitude_rabi_f0g1_general, rf_flux_modulation_general, dragpulse_calibration,
# cavity2qubit, pulse_probe_spectroscopy_prepulse, rfsoc_tof_calibration ---------------------------------------------
def _v1_len(prog, t, ch):
    """A length as v1 played us2cycles(t) (tProc cycles) in a generator register."""
    return prog.cycles2us(int(np.round(t * V1_TPROC_MHZ)), gen_ch=ch)


# ---- amplitude_rabi_ef -----------------------------------------------------------------------------------------
@pytest.mark.parametrize("pulse_type, pulse_ge", [("gauss", True), ("const", False)])
def test_amplitude_rabi_ef(cfg, pulse_type, pulse_ge):
    from mmlab.experiments.single_qubit.amplitude_rabi_ef import AmplitudeRabiEFExperiment
    x = make(AmplitudeRabiEFExperiment, cfg, respond=noisy, qubit=0, start=0, step=1000, expts=9,
             pulse_type=pulse_type, pulse_ge=pulse_ge, normalize=False)
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (9,), k
    p, qch = x.prog, 2
    want = (["pi_qubit_ge"] if pulse_ge else []) + ["pi_ef_test", "pi_qubit_ge"]
    assert pulses_on(p, qch) == want
    assert np.allclose(par(p, "pi_ef_test", "gain"), 1000 * G * np.arange(9), atol=1e-6)
    assert p.get_pulse_param("pi_ef_test", "freq") == pytest.approx(cfg.device.qubit.f_ef[0], abs=1e-3)
    sigma = cfg.device.qubit.pulses.pi_ef.sigma[0]
    want_len = 4 * sigma if pulse_type == "gauss" else sigma
    key = "total_length" if pulse_type == "gauss" else "length"
    assert p.get_pulse_param("pi_ef_test", key) == pytest.approx(want_len, abs=3e-3)
    x.analyze()


def test_amplitude_rabi_ef_refuses(cfg):
    from mmlab.experiments.single_qubit.amplitude_rabi_ef import AmplitudeRabiEFExperiment
    x = make(AmplitudeRabiEFExperiment, cfg, qubit=0, start=0, step=10, expts=3, pulse_type="gauss", sigma_test=0)
    with pytest.raises(NotImplementedError, match="sigma_test"):
        x.acquire()


# ---- amplitude_rabi_f0g1_general ---------------------------------------------------------------------------------
F0G1_AMP = dict(start=1000, step=2000, expts=4, freq=2009.0, length=0.6, ramp_sigma=0.005, err_amp_reps=1,
                pi_ge_before=True, pi_ef_before=True, pi_ef_after=True, prepulse=False, active_reset=False,
                check_man_reset=[False, 1], swap_lossy=False, normalize=False)


@pytest.mark.parametrize("v1_clock, active_reset", [(True, False), (False, True)])
def test_amplitude_rabi_f0g1_general(cfg, v1_clock, active_reset):
    from mmlab.experiments.single_qubit.amplitude_rabi_f0g1_general import AmplitudeRabiGeneralF0g1Experiment
    x = make(AmplitudeRabiGeneralF0g1Experiment, cfg, respond=noisy,
             **dict(F0G1_AMP, f0g1_v1_length_clock=v1_clock, active_reset=active_reset, pre_selection_reset=True,
                    man_reset=False, storage_reset=False))
    d = x.acquire()
    assert d["xpts"].shape == d["avgi"].shape == d["avgq"].shape == (4,)
    if active_reset:
        assert d["idata"].shape == (4, REPS * reads(True))
    else:
        assert d["idata"].shape == (0,)
    p = x.prog
    sch, qch = p._ch(p.f0g1_ch), p._ch(p.qubit_chs)
    assert pulses_on(p, sch) == ["pi_test"] * 3                                   # 2 err_amp_reps + 1
    assert p.get_pulse_param("pi_test", "gain") == pytest.approx(7000 * G, abs=1e-4)   # last point
    assert p.get_pulse_param("pi_test", "freq") == pytest.approx(2009.0, abs=1e-3)
    want = _v1_len(p, 0.6, sch) if v1_clock else 0.6
    assert p.get_pulse_param("pi_test", "length") == pytest.approx(want, abs=3e-3)
    if v1_clock:
        assert want == pytest.approx(0.6 * V1_TPROC_MHZ / 399.36, abs=3e-3)          # ~7.7 % long
    qpulses = [n for n in pulses_on(p, qch)]
    assert qpulses[-3:] == ["pi_qubit_ge", "pi_qubit_ef", "pi_qubit_ef"]


def test_amplitude_rabi_f0g1_general_arb_waveform(cfg):
    from mmlab.experiments.single_qubit.amplitude_rabi_f0g1_general import AmplitudeRabiGeneralF0g1Experiment
    x = make(AmplitudeRabiGeneralF0g1Experiment, cfg, **dict(F0G1_AMP, use_arb_waveform=True))
    with pytest.raises(NotImplementedError, match="add_flat_top_gauss"):
        x.acquire()


# ---- rf_flux_modulation_general ----------------------------------------------------------------------------------
RF_MOD = dict(start=0, step=0.5, expts=3, displaced_cavity="manipulate", flux_drive=["low", 900.0, 3000, 0.01],
              manipulate_drive=[4980.0, 2000, 0.2], delay_man2flux=0.1, qubit_resolved_pi=[3560.0, 500, 1.0, 0.02])


@pytest.mark.parametrize("v1_clock", [True, False])
def test_rf_flux_modulation_general(cfg, v1_clock):
    from mmlab.experiments.single_qubit.rf_flux_modulation_general import RfModulationGeneralExperiment
    x = make(RfModulationGeneralExperiment, cfg, respond=noisy, **dict(RF_MOD, rf_v1_length_clock=v1_clock))
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (3,), k
    p = x.prog                                     # last point: length 1.0
    mch, fch, qch = 3, 1, 2
    L = (lambda t, ch: _v1_len(p, t, ch)) if v1_clock else (lambda t, ch: t)
    assert pulses_on(p, mch) == ["cav_drive"] and pulses_on(p, fch) == ["rf_test"]
    assert pulses_on(p, qch) == ["pi_qubit_resolved"]
    assert p.get_pulse_param("cav_drive", "length") == pytest.approx(L(0.2, mch), abs=3e-3)
    assert p.get_pulse_param("cav_drive", "gain") == pytest.approx(2000 * G, abs=1e-6)
    assert p.get_pulse_param("rf_test", "length") == pytest.approx(L(1.0, fch), abs=3e-3)
    assert p.get_pulse_param("rf_test", "freq") == pytest.approx(900.0, abs=1e-3)
    assert p.get_pulse_param("pi_qubit_resolved", "length") == pytest.approx(L(1.0, qch), abs=3e-3)
    assert p.get_pulse_param("pi_qubit_resolved", "freq") == pytest.approx(3560.0, abs=1e-3)
    x.analyze(fit=False)


def test_rf_flux_modulation_general_zero_length_and_storage(cfg):
    from mmlab.experiments.single_qubit.rf_flux_modulation_general import RfModulationGeneralExperiment
    x = make(RfModulationGeneralExperiment, cfg, **dict(RF_MOD, expts=1))
    x.acquire()
    assert pulses_on(x.prog, 1) == []                   # length 0: no RF pulse, as v1
    x = make(RfModulationGeneralExperiment, cfg, **dict(RF_MOD, displaced_cavity="storage"))
    with pytest.raises(Exception, match="storage_in"):
        x.acquire()


# ---- dragpulse_calibration ---------------------------------------------------------------------------------------
DRAG = dict(qubit=0, Drag_sigma=[0.03, 0.03], Drag_beta=[0.5, 0.7], Drag_gain=[5000, 6000], pulse_round=3)


@pytest.mark.parametrize("check_ef", [False, True])
def test_drag_calibration(cfg, check_ef):
    from mmlab.experiments.single_qubit.dragpulse_calibration import DragCalibrationExperiment
    x = make(DragCalibrationExperiment, cfg, respond=noisy, **dict(DRAG, CheckEF=check_ef))
    d = x.acquire()
    assert d["I"].shape == d["Q"].shape == (REPS,)
    p, qch = x.prog, 2
    train = list(p.train) * 3
    assert pulses_on(p, qch) == (["pi_qubit_ge"] + train + ["pi_qubit_ge"] if check_ef else train)
    a, b = p.train
    assert p.get_pulse_param(a, "phase") == pytest.approx(0, abs=1e-3)
    assert p.get_pulse_param(b, "phase") == pytest.approx(180, abs=1e-3)
    if check_ef:
        assert p.get_pulse_param(a, "freq") == pytest.approx(cfg.device.qubit.f_ef[0], abs=1e-3)
        assert p.get_pulse_param(a, "gain") == pytest.approx(6000 * G, abs=1e-6)
        df = cfg.device.qubit.f_ef[0] - cfg.device.qubit.f_ge[0]
        assert p.drag_delta == p.freq2reg(df, gen_ch=qch) and abs(p.drag_delta) > 1e6    # v1's register value
    else:
        assert p.get_pulse_param(a, "freq") == pytest.approx(cfg.device.qubit.f_ge[0], abs=1e-3)
        assert p.get_pulse_param(a, "gain") == pytest.approx(5000 * G, abs=1e-6)
        sigma = cfg.device.qubit.pulses.pi_ge.sigma[0]
        assert p.get_pulse_param(a, "total_length") == pytest.approx(4 * sigma, abs=3e-3)


def test_drag_calibration_delta_mhz(cfg):
    from mmlab.experiments.single_qubit.dragpulse_calibration import DragCalibrationExperiment
    x = make(DragCalibrationExperiment, cfg, **dict(DRAG, CheckEF=True, drag_v1_delta=False))
    x.acquire()
    df = cfg.device.qubit.f_ef[0] - cfg.device.qubit.f_ge[0]
    assert x.prog.drag_delta == pytest.approx(df)


# ---- cavity2qubit ------------------------------------------------------------------------------------------------
C2Q = dict(start=-20, step=20, expts=3, qubit_resolved_pi=[3560.0, 800, 0.1, 0.5], prepulse=True,
           pre_sweep_pulse=[[4980.0], [2000], [1.0], [0], [6], ["const"], [0.0]])


def test_cavity2qubit(cfg):
    from mmlab.experiments.single_qubit.cavity2qubit import Cavity2QubitSweepExperiment
    x = make(Cavity2QubitSweepExperiment, cfg, respond=noisy, **C2Q)
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (3,), k
    assert np.allclose(d["xpts"], [-20, 0, 20])
    p, qch, mch = x.prog, 2, 3                       # last point: +20 qubit-generator cycles
    assert pulses_on(p, qch) == ["c2q_delay", "pi_qubit_resolved", "resolved_wait", "pi_qubit_resolved"]
    assert p.get_pulse_param("c2q_delay", "length") == pytest.approx(p.cycles2us(20, gen_ch=qch), abs=1e-6)
    assert p.get_pulse_param("c2q_delay", "gain") == 0
    assert p.get_pulse_param("resolved_wait", "length") == pytest.approx(_v1_len(p, 0.5, qch), abs=3e-3)
    assert p.get_pulse_param("pi_qubit_resolved", "total_length") == pytest.approx(0.4, abs=3e-3)
    assert len(pulses_on(p, mch)) == 1


def test_cavity2qubit_negative_and_bad_code(cfg):
    from mmlab.experiments.single_qubit.cavity2qubit import Cavity2QubitSweepExperiment
    x = make(Cavity2QubitSweepExperiment, cfg, **dict(C2Q, start=-20, expts=1))
    x.acquire()
    p = x.prog
    assert pulses_on(p, 3)[0] == "c2q_delay" and "c2q_delay" not in pulses_on(p, 2)
    bad = dict(C2Q, pre_sweep_pulse=[[4980.0], [2000], [1.0], [0], [5], ["const"], [0.0]])
    x = make(Cavity2QubitSweepExperiment, cfg, **bad)
    with pytest.raises(ValueError, match="line code 5"):
        x.acquire()


# ---- pulse_probe_spectroscopy_prepulse ---------------------------------------------------------------------------
PP_PRE = dict(qubit=0, start=3560, step=0.2, expts=11, length=1.0, gain=1500, sigma=0.01, prepulse=True,
              ECD_prepulse=False, wait_qubit=False,
              pre_sweep_pulse=[[3568.47, 2007.54, 4980.0], [10964, 15000, 1000], [0, 0.6, 0.3], [0, 0, 90],
                               [2, 5, 6], ["gaussian", "flat_top", "const"], [0.035, 0.005, 0.0]])


def test_pulse_probe_prepulse(cfg):
    from mmlab.experiments.single_qubit.pulse_probe_spectroscopy_prepulse import PulseProbePrePulseSpectroscopyExperiment
    x = make(PulseProbePrePulseSpectroscopyExperiment, cfg, respond=noisy, **PP_PRE)
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (11,), k
    p, qch, sch, mch = x.prog, 2, 0, 3
    assert np.allclose(par(p, "probe", "freq"), d["xpts"], atol=1e-3)
    assert p.get_pulse_param("probe", "length") == pytest.approx(1.0, abs=3e-3)
    assert p.get_pulse_param("probe", "gain") == pytest.approx(1500 * G, abs=1e-6)
    qp, sp, mp = pulses_on(p, qch), pulses_on(p, sch), pulses_on(p, mch)
    assert len(qp) == 2 and qp[-1] == "probe" and len(sp) == 1 and len(mp) == 1
    assert p.get_pulse_param(qp[0], "total_length") == pytest.approx(4 * 0.035, abs=3e-3)
    assert p.get_pulse_param(sp[0], "length") == pytest.approx(0.6, abs=3e-3)
    assert p.get_pulse_param(sp[0], "total_length") == pytest.approx(0.6 + 4 * 0.005, abs=5e-3)  # 4-sigma ramps
    assert p.get_pulse_param(mp[0], "phase") == pytest.approx(90, abs=1e-3)
    x.analyze()


@pytest.mark.parametrize("bad, err", [(dict(ECD_prepulse=True), NotImplementedError), (dict(wait_qubit=True), ValueError)])
def test_pulse_probe_prepulse_dead_paths(cfg, bad, err):
    from mmlab.experiments.single_qubit.pulse_probe_spectroscopy_prepulse import PulseProbePrePulseSpectroscopyExperiment
    x = make(PulseProbePrePulseSpectroscopyExperiment, cfg, **dict(PP_PRE, **bad))
    with pytest.raises(err):
        x.acquire()


# ---- rfsoc_tof_calibration ---------------------------------------------------------------------------------------
def test_tof_calibration(cfg):
    from mmlab.experiments.single_qubit.rfsoc_tof_calibration import ToFCalibrationExperiment
    x = make(ToFCalibrationExperiment, cfg, qubit=0, frequency=749.5, gain=8000, pulse_length=0.5,
             readout_length=1.0, trig_offset=100)
    x.im[x.cfg.aliases.soc]._total_count = 1      # the mock's tProc counter (set by start_readout, which the
    d = x.acquire()                               # decimated path does not call): one shot per round
    p = x.prog
    n = p.us2cycles(1.0, ro_ch=p.adc_ch)
    for k in ("i", "q", "amps", "phases"):
        assert d[k].ndim == 1 and abs(len(d[k]) - n) <= 1, k
    assert p.reps == 1
    assert p.get_pulse_param("tof_pulse", "length") == pytest.approx(0.5, abs=3e-3)
    assert p.get_pulse_param("tof_pulse", "gain") == pytest.approx(8000 * G, abs=1e-6)
    x.analyze()
