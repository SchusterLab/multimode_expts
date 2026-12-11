"""Ports of the remaining qubit_cavity modules (displacement amplitude calibration, ECD, ECD readout spectroscopy,
demolition readout, small-chi calibration, photon-resolved pulse probe, out-and-back, the cat Wigner tomography) and of
transduction/fock_decoder; plus the transduction process-tomography preparation played by the v2 1-mode Wigner. Each
compiles on the pinned config and acquires on MockQickSocV2; the tests check the key pulses (displacements, ECD
segments, conditional and parity pulses) against v1's intent and the data shapes v1's analysis reads."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from mmlab import config  # noqa: E402
from mmlab.hw import V1_TPROC_MHZ  # noqa: E402
from tests.labdev.test_mmlab_core import SOCCFG  # noqa: E402
from tests.labdev.test_port_cavity import make, noisy, par, pulses_on  # noqa: E402
from tests.labdev.test_port_qsim import check_table, with_prefix  # noqa: E402
from tests.labdev.test_port_qsim_small import steps  # noqa: E402

REPS = 10
G = 1 / 32766
GEN_MHZ = 399.36                                  # gens 0-5 fabric clock (v1 gens 0-3 too: qubit, manipulate)


@pytest.fixture(scope="module")
def cfg():
    return config.pinned()


def v1_on_gen(t_us):
    """v1 us2cycles(t) without gen_ch (tProc cycles) played on a 399.36 MHz generator."""
    return round(t_us * V1_TPROC_MHZ) / GEN_MHZ


def delays(prog):
    return [s[1] for s in steps(prog) if s[0] == "D"]


def write_ecd(path, cav, qub):
    with open(str(path) + ".npy", "wb") as f:
        np.save(f, np.asarray(cav, dtype=complex))
        np.save(f, np.asarray(qub, dtype=complex))
    return str(path)


# segments: [both off], [cavity on], [qubit on], [cavity sigma 0 -> skipped], [both on -> nothing]
CAV = [[0, 20], [3000 * np.exp(0.3j), 25], [0, 15], [0, 0], [500, 12]]
QUB = [[0, 20], [0, 10], [5000 * np.exp(-1.0j), 15], [100, 30], [700, 12]]


# ---- displace_amplitude_calibration --------------------------------------------------------------------------------
DISP_CAL = dict(gain_start=1000, gain_step=500, gain_expts=3, displace_sigma=20, tp=100, guessed_chi=-0.3,
                repeat_time=2, cavity_name=0, check_type="X")


def v1_ratio(chi, tp_cyc, sigma_cyc, gen_clock=False):
    tp = tp_cyc / V1_TPROC_MHZ
    L = 4 * sigma_cyc / (GEN_MHZ if gen_clock else V1_TPROC_MHZ)
    return np.cos(np.pi * 2 * chi / 4 * (2 * tp + 3 * L)) / np.cos(np.pi * 2 * chi / 4 * L)


@pytest.mark.parametrize("v1_clock, check", [(True, "X"), (False, "Y")])
def test_displace_amplitude_calibration(cfg, v1_clock, check):
    from mmlab.experiments.qubit_cavity.displace_amplitude_calibration import DisplaceCalibrationExperiment
    x = make(DisplaceCalibrationExperiment, cfg, respond=noisy,
             **dict(DISP_CAL, check_type=check, disp_cal_v1_ratio_clock=v1_clock))
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (3,), k
    assert np.allclose(d["xpts"], [1000, 1500, 2000])
    p = x.prog
    r = v1_ratio(-0.3, 100, 20, gen_clock=not v1_clock)
    assert p.ratio == pytest.approx(r)
    qch, mch = p._ch(p.qubit_chs), p._ch(p.man_ch)
    assert pulses_on(p, mch) == ["disp_out", "disp_back", "disp_back", "disp_out"] * 2
    assert p.get_pulse_param("disp_out", "gain") == pytest.approx(2000 * G, abs=1e-6)
    assert p.get_pulse_param("disp_back", "gain") == pytest.approx(int(2000 * r) * G, abs=1e-6)
    assert p.get_pulse_param("disp_out", "phase") == pytest.approx(0, abs=1e-3)
    assert p.get_pulse_param("disp_back", "phase") == pytest.approx(180, abs=1e-3)
    assert p.get_pulse_param("disp_out", "freq") == pytest.approx(cfg.device.manipulate.f_ge[0], abs=1e-3)
    assert p.get_pulse_param("disp_out", "total_length") == pytest.approx(4 * 20 / GEN_MHZ, abs=3e-3)
    assert pulses_on(p, qch) == ["hpi_init", "hpi_post"]
    assert p.get_pulse_param("hpi_post", "phase") == pytest.approx(0 if check == "X" else 270, abs=1e-3)
    assert p.get_pulse_param("hpi_init", "gain") == pytest.approx(cfg.device.qubit.pulses.hpi_ge.gain[0] * G, abs=1e-6)
    assert delays(p).count(pytest.approx(100 / V1_TPROC_MHZ)) == 4                      # tp, v1 tProc cycles
    x.analyze()


def test_displace_amplitude_calibration_gain_overflow(cfg):
    from mmlab.experiments.qubit_cavity.displace_amplitude_calibration import DisplaceCalibrationExperiment
    x = make(DisplaceCalibrationExperiment, cfg, **dict(DISP_CAL, gain_start=40000, gain_expts=1))
    with pytest.raises(ValueError, match="32766"):
        x.acquire()


# ---- ecd ------------------------------------------------------------------------------------------------------------
def ecd_expt(fname, **kw):
    e = dict(start=3565, step=0.1, expts=8, length=1.0, gain=73, sigma=0.1, wait_qubit=False, qubit=0, qubit_ge=False,
             qubit_ef=False, f0g1_cavity=0, normalize=False, ECD_pulse=True, cavity_name=0, man_delay=610,
             pulse_fname=fname)
    e.update(kw)
    return e


@pytest.mark.parametrize("v1_clock", [True, False])
def test_ecd(cfg, tmp_path, v1_clock):
    from mmlab.experiments.qubit_cavity.ecd import ECDExperiment
    fn = write_ecd(tmp_path / "ecd", CAV, QUB)
    x = make(ECDExperiment, cfg, respond=noisy, **ecd_expt(fn, qubit_ge=True, ecd_v1_length_clock=v1_clock))
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (8,), k
    assert np.allclose(d["xpts"], 3565 + 0.1 * np.arange(8))
    p = x.prog
    qch, mch = p._ch(p.qubit_chs), p._ch(p.man_ch)
    L = v1_on_gen if v1_clock else (lambda t: t)
    q_names = [n for n in pulses_on(p, qch)]
    m_names = pulses_on(p, mch)
    assert q_names[0] == "pi_qubit_ge" and q_names[-1] == "probe"
    q_seg, m_seg = q_names[1:-1], m_names[1:]
    assert m_names[0] == "man_delay"
    assert p.get_pulse_param("man_delay", "gain") == 0
    assert p.get_pulse_param("man_delay", "length") == pytest.approx(610 / GEN_MHZ, abs=3e-3)   # gen cycles
    # segment 0: waits on both; 1: qubit wait, cavity Gaussian; 2: qubit Gaussian, cavity wait; 3, 4: nothing
    assert [n.split("_")[1][:5] for n in q_seg] == ["wait2", "wait2", "g2"]
    assert [n.split("_")[1][:5] for n in m_seg] == ["wait3", "g3", "wait3"]
    assert p.get_pulse_param(q_seg[0], "length") == pytest.approx(L(0.020), abs=1e-3)
    assert p.get_pulse_param(m_seg[0], "length") == pytest.approx(L(0.020), abs=1e-3)
    assert p.get_pulse_param(q_seg[1], "length") == pytest.approx(L(0.010), abs=3e-3)
    cav_g, qub_g = m_seg[1], q_seg[2]
    assert p.get_pulse_param(cav_g, "total_length") == pytest.approx(4 * L(0.025), abs=3e-3)
    assert p.get_pulse_param(cav_g, "gain") == pytest.approx(3000 * G, abs=1e-6)
    assert p.get_pulse_param(cav_g, "phase") == pytest.approx(np.degrees(0.3), abs=1e-3)
    assert p.get_pulse_param(cav_g, "freq") == pytest.approx(cfg.device.manipulate.f_ge[0], abs=1e-3)
    assert p.get_pulse_param(qub_g, "total_length") == pytest.approx(4 * L(0.015), abs=3e-3)
    assert p.get_pulse_param(qub_g, "gain") == pytest.approx(5000 * G, abs=1e-6)
    assert p.get_pulse_param(qub_g, "phase") == pytest.approx(np.degrees(-1.0) % 360, abs=1e-3)
    assert p.get_pulse_param(qub_g, "freq") == pytest.approx(cfg.device.qubit.f_ge[0], abs=1e-3)
    # every segment pulse at t='auto' (back to back per line), no sync between segments
    s = steps(p)
    i0 = next(k for k, st in enumerate(s) if st[0] == "P" and st[1] == "man_delay")
    i1 = next(k for k, st in enumerate(s) if st[0] == "P" and st[1] == "probe")
    seg = s[i0:i1]
    assert all(st[2] == "auto" for st in seg if st[0] == "P")
    assert [st for st in seg if st[0] == "D"] == [("D", 0)]                                 # the sync before the probe
    assert np.allclose(par(p, "probe", "freq"), d["xpts"], atol=1e-3)
    assert p.get_pulse_param("probe", "length") == pytest.approx(1.0, abs=3e-3)
    x.analyze()


def test_ecd_f0g1_needs_qm(cfg, tmp_path):
    from mmlab.experiments.qubit_cavity.ecd import ECDExperiment
    fn = write_ecd(tmp_path / "ecd", CAV[:1], QUB[:1])
    x = make(ECDExperiment, cfg, **ecd_expt(fn, f0g1_cavity=1))
    with pytest.raises(ValueError, match="device.QM.pulses.f0g1"):
        x.acquire()
    x = make(ECDExperiment, cfg, respond=noisy, **ecd_expt(fn, f0g1_cavity=1, ECD_pulse=False))
    x.cfg.device.QM = dict(pulses=dict(f0g1=dict(freq=[2007.5], length=[0.6], gain=[15000], sigma=0.005)))
    x.acquire()
    p = x.prog
    assert pulses_on(p, p._ch(p.qubit_chs)) == ["pi_qubit_ge", "pi_qubit_ef", "probe"]
    assert pulses_on(p, p._ch(p.f0g1_ch)) == ["f0g1"]
    assert p.get_pulse_param("f0g1", "freq") == pytest.approx(2007.5, abs=1e-3)
    assert p.get_pulse_param("f0g1", "length") == pytest.approx(0.6, abs=3e-3)
    assert p.get_pulse_param("f0g1", "total_length") == pytest.approx(0.6 + 4 * v1_on_gen(0.005), abs=3e-3)


@pytest.mark.parametrize("bad, exc, match", [(dict(normalize=True), NotImplementedError, "normalize"),
                                             (dict(wait_qubit=True), ValueError, "cycles_add_to_R")])
def test_ecd_dead_paths(cfg, tmp_path, bad, exc, match):
    from mmlab.experiments.qubit_cavity.ecd import ECDExperiment
    fn = write_ecd(tmp_path / "ecd", CAV[:1], QUB[:1])
    x = make(ECDExperiment, cfg, **ecd_expt(fn, **bad))
    with pytest.raises(exc, match=match):
        x.acquire()


# ---- ecd_read_spec ------------------------------------------------------------------------------------------------
def read_spec(fname, **kw):
    e = dict(start=746, step=0.025, expts=3, pulse_e=True, pulse_f=True, pulse_cavity=True,
             cavity_pulse=[4984.37, 8000, 2, 0], qubit=0, cavity_name=0, pulse_fname=fname)
    e.update(kw)
    return e


def test_ecd_read_spec(cfg, tmp_path):
    from mmlab.experiments.qubit_cavity.ecd_read_spec import ECDReadSpecExperiment
    fn = write_ecd(tmp_path / "zero", [[0, 20], [0, 0], [0, 15]], [[0, 20], [0, 5], [0, 30]])
    x = make(ECDReadSpecExperiment, cfg, respond=noisy, **read_spec(fn))
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (3,), k
    p = x.prog
    assert p.get_pulse_param("readout", "freq") == pytest.approx(746 + 0.05, abs=1e-3)       # the last point
    assert p.get_pulse_param("readout", "phase") == pytest.approx(0, abs=1e-3)
    assert pulses_on(p, p.qubit_ch)[:2] == ["pi_qubit", "pi_ef_qubit"]
    assert p.get_pulse_param("cavity", "length") == pytest.approx(2, abs=3e-3)
    assert p.get_pulse_param("cavity", "gain") == pytest.approx(8000 * G, abs=1e-6)
    waits_q = pulses_on(p, p.qubit_ch)[2:]
    assert len(waits_q) == 2 and all(p.get_pulse_param(n, "gain") == 0 for n in waits_q)    # segment 1 skipped
    assert p.get_pulse_param(waits_q[1], "length") == pytest.approx(v1_on_gen(0.030), abs=1e-3)
    s = steps(p)
    i = next(k for k, st in enumerate(s) if st[0] == "P" and st[1] == waits_q[0])
    assert s[i:i + 4] == [("P", waits_q[0], "auto"), s[i + 1], ("D", 0), s[i + 3]] and s[i + 1][2] == "auto"
    x.analyze()


def test_ecd_read_spec_driven_segment_raises(cfg, tmp_path):
    from mmlab.experiments.qubit_cavity.ecd_read_spec import ECDReadSpecExperiment
    fn = write_ecd(tmp_path / "ecd", CAV, QUB)
    x = make(ECDReadSpecExperiment, cfg, **read_spec(fn))
    with pytest.raises(NotImplementedError, match="add_gauss_ecd_specific1"):
        x.acquire()


# ---- non_demolution_readout --------------------------------------------------------------------------------------
MIDDLE = dict(sigma=[0.1], gain=[2000])


@pytest.mark.parametrize("pi_pulse", [True, False])
def test_demolution_measurement(cfg, pi_pulse):
    from mmlab.experiments.qubit_cavity.non_demolution_readout import DemolutionMeasurementExperiment
    x = make(DemolutionMeasurementExperiment, cfg, respond=noisy, time_start=0.1, time_step=0.5, time_expts=3,
             pi_pulse=pi_pulse)
    x.cfg.device.qubit.pulses.pi_ge_middle = MIDDLE
    d = x.acquire()
    assert d["avgi"].shape == (3, 1, 2) and d["i0"].shape == (3, 2, REPS) and d["q0"].shape == (3, 2, REPS)
    assert d["i1"].shape == (0,)
    p = x.prog
    qch = p._ch(p.qubit_chs)
    assert pulses_on(p, qch) == (["hpi_qubit", "pi_middle_qubit"] if pi_pulse else ["hpi_qubit"])
    assert p.get_pulse_param("pi_middle_qubit", "gain") == pytest.approx(2000 * G, abs=1e-6)
    assert p.get_pulse_param("pi_middle_qubit", "total_length") == pytest.approx(0.4, abs=3e-3)
    s = steps(p)
    r = [k for k, st in enumerate(s) if st[0] == "P" and st[1] == "readout"]
    assert len(r) == 2 and s[r[0] + 1] == ("D", pytest.approx(1.1)) and s[r[0] + 2] == ("D", 0.05)  # last wait 1.1 us


def test_demolution_needs_pi_ge_middle(cfg):
    from mmlab.experiments.qubit_cavity.non_demolution_readout import DemolutionMeasurementExperiment
    x = make(DemolutionMeasurementExperiment, cfg, time_start=0.1, time_step=0.5, time_expts=1, pi_pulse=False)
    with pytest.raises(ValueError, match="pi_ge_middle"):
        x.acquire()


# ---- small_chi_calibration ---------------------------------------------------------------------------------------
SMALL_CHI = dict(phase_start=0, phase_step=30, phase_expts=3, pulse_ge=True, displace_number=2, tp=0.2,
                 displace_gain=3000, displace_sigma=0.05, cavity_name=0, wait_time_r=1.0)


@pytest.mark.parametrize("v1_clock", [True, False])
def test_small_chi_calibration(cfg, v1_clock):
    from mmlab.experiments.qubit_cavity.small_chi_calibration import OutBackMeasurementExperiment
    x = make(OutBackMeasurementExperiment, cfg, respond=noisy, **dict(SMALL_CHI, small_chi_v1_sigma_clock=v1_clock))
    x.cfg.device.qubit.pulses.pi_ge_middle = MIDDLE
    x.cfg.device.manipulate.cycles_add_to_Q = 50
    d = x.acquire()
    assert np.allclose(d["xpts"], [0, 30, 60])
    assert d["avgi"].shape == (3, 1, 2) and d["i0"].shape == (3, 2, REPS)
    p = x.prog
    qch, mch = p._ch(p.qubit_chs), p._ch(p.man_ch)
    assert pulses_on(p, mch) == ["disp_out", "disp_back"] * 2
    assert p.get_pulse_param("disp_back", "phase") == pytest.approx(60, abs=1e-3)
    assert p.get_pulse_param("disp_out", "gain") == pytest.approx(3000 * G, abs=1e-6)
    sigma = v1_on_gen(0.05) if v1_clock else 0.05
    assert p.get_pulse_param("disp_out", "total_length") == pytest.approx(4 * sigma, abs=3e-3)
    assert pulses_on(p, qch) == ["pi_qubit", "pi_middle_qubit"]
    pi = cfg.device.qubit.pulses.pi_ge                     # the "middle" pulse plays the pi_ge sigma and gain (v1)
    assert p.get_pulse_param("pi_middle_qubit", "gain") == pytest.approx(pi.gain[0] * G, abs=1e-6)
    assert p.get_pulse_param("pi_middle_qubit", "total_length") == pytest.approx(4 * pi.sigma[0], abs=3e-3)
    assert delays(p)[delays(p).index(pytest.approx(50 / V1_TPROC_MHZ))] == pytest.approx(50 / V1_TPROC_MHZ)


@pytest.mark.parametrize("what", ["pi_ge_middle", "cycles_add_to_Q"])
def test_small_chi_missing_config(cfg, what):
    from mmlab.experiments.qubit_cavity.small_chi_calibration import OutBackMeasurementExperiment
    x = make(OutBackMeasurementExperiment, cfg, **SMALL_CHI)
    if what == "cycles_add_to_Q":
        x.cfg.device.qubit.pulses.pi_ge_middle = MIDDLE
    with pytest.raises(ValueError, match=what):
        x.acquire()


# ---- photo_resolved_pulse_probe ----------------------------------------------------------------------------------
PHOTON = dict(start=3560, step=0.1, expts=8, length=1.0, gain=200, qubit=0, cavity_drive=True, cavity_name=1,
              cavity_gain=300, cavity_length=1.5, wait_qubit=False)


@pytest.mark.parametrize("cavity_drive", [True, False])
def test_photon_resolved_pulse_probe(cfg, cavity_drive):
    from mmlab.experiments.qubit_cavity.photo_resolved_pulse_probe import PulseProbePhotonResolvedExperiment
    x = make(PulseProbePhotonResolvedExperiment, cfg, respond=noisy, **dict(PHOTON, cavity_drive=cavity_drive))
    x.cfg.device.manipulate.cycles_add_to_Q = 50
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (8,), k
    p = x.prog
    qch, mch = p._ch(p.qubit_chs), p._ch(p.man_ch)
    assert pulses_on(p, qch) == ["probe"]
    assert np.allclose(par(p, "probe", "freq"), d["xpts"], atol=1e-3)
    assert p.get_pulse_param("probe", "length") == pytest.approx(1.0, abs=3e-3)
    if cavity_drive:
        assert pulses_on(p, mch) == ["cavity_drive"]
        assert p.get_pulse_param("cavity_drive", "freq") == pytest.approx(cfg.device.manipulate.f_ge[1], abs=1e-3)
        assert p.get_pulse_param("cavity_drive", "length") == pytest.approx(1.5, abs=3e-3)
    s = steps(p)
    i = next(k for k, st in enumerate(s) if st[0] == "P" and st[1] == "probe")
    assert s[i - 1] == ("D", pytest.approx(50 / V1_TPROC_MHZ))                 # cycles_add_to_Q, v1 tProc cycles
    x.analyze()


def test_photon_resolved_needs_cycles_add_to_q(cfg):
    from mmlab.experiments.qubit_cavity.photo_resolved_pulse_probe import PulseProbePhotonResolvedExperiment
    x = make(PulseProbePhotonResolvedExperiment, cfg, **PHOTON)
    with pytest.raises(ValueError, match="cycles_add_to_Q"):
        x.acquire()


# ---- out_and_back ------------------------------------------------------------------------------------------------
OAB = dict(start=0, step=0.1, expts=6, qubit=0, normalize=False, parity_meas=True, manipulate=1, displace=[0.2, 1],
           ramp=[0.005, 0.1], f0g1_cavity=0)


@pytest.mark.parametrize("v1_clock", [True, False])
def test_out_and_back(cfg, v1_clock):
    from mmlab.experiments.qubit_cavity.out_and_back import OutAndBackExperiment
    x = make(OutAndBackExperiment, cfg, respond=noisy, **dict(OAB, oab_v1_length_clock=v1_clock))
    x.cfg.device.QM = dict(chi_shift_matrix=[[0, -0.3]])
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (6,), k
    p, man = x.prog, cfg.device.manipulate
    qch, mch = p._ch(p.qubit_chs), p._ch(p.man_ch)
    assert pulses_on(p, mch) == ["displace", "man_wait"]
    assert p.get_pulse_param("displace", "gain") == pytest.approx(int(1 / man.gain_to_alpha[0]) * G, abs=1e-6)
    assert p.get_pulse_param("displace", "total_length") == pytest.approx(0.8, abs=3e-3)
    ramp_gain = int(man.freq_to_alpha[0] / man.gain_to_alpha[0] * 0.1 * 1)
    assert p.get_pulse_param("man_wait", "gain") == pytest.approx(ramp_gain * G, abs=1.01 * G)   # flat_top: even
    assert p.get_pulse_param("man_wait", "freq") == pytest.approx(man.f_ge[0] + 0.1, abs=1e-3)
    L = v1_on_gen if v1_clock else (lambda t: t)
    assert p.get_pulse_param("man_wait", "length") == pytest.approx(L(0.5), abs=3e-3)          # the last point
    assert p.get_pulse_param("man_wait", "total_length") == pytest.approx(L(0.5) + 4 * L(0.005), abs=3e-3)
    assert pulses_on(p, qch) == ["parity_hpi_0", "parity_hpi_180"]
    assert p.get_pulse_param("parity_hpi_180", "phase") == pytest.approx(180, abs=1e-3)
    assert pytest.approx(np.pi / 0.3) in delays(p)
    x.analyze()


def test_out_and_back_zero_length_and_no_parity(cfg):
    from mmlab.experiments.qubit_cavity.out_and_back import OutAndBackExperiment
    x = make(OutAndBackExperiment, cfg, respond=noisy, **dict(OAB, expts=1, parity_meas=False))
    x.acquire()
    p = x.prog
    assert pulses_on(p, p._ch(p.man_ch)) == ["displace"] and pulses_on(p, p._ch(p.qubit_chs)) == []
    s = steps(p)
    i = next(k for k, st in enumerate(s) if st[0] == "P" and st[1] == "readout" and k > 2)
    assert s[i - 1] == ("D", 0)                                                  # readout right after the sync (v1)


@pytest.mark.parametrize("bad, exc, match", [(dict(), ValueError, "chi_shift_matrix"),
                                             (dict(normalize=True), NotImplementedError, "normalize")])
def test_out_and_back_dead_paths(cfg, bad, exc, match):
    from mmlab.experiments.qubit_cavity.out_and_back import OutAndBackExperiment
    x = make(OutAndBackExperiment, cfg, **dict(OAB, **bad))
    with pytest.raises(exc, match=match):
        x.acquire()


# ---- single_mode_cats_wigner_tomography --------------------------------------------------------------------------
def cats(tmp_path, **kw):
    path = tmp_path / "alphas.npy"
    np.save(path, np.array([0.5 + 0.2j, -1.0j]))
    e = dict(displacement_path=str(path), gain2alpha=0.001, displace_length=0.1, displace_pre_sigma=0.05,
             cavity_name=0, phase_pre=30, amp_pre=2000, photon_releasing=2.0, optpulse=False, prepulse=True,
             pre_sweep_pulse=[[3568.0, 2007.5, 100.0], [10000, 15000, 0], [0, 0.6, 0.3], [0, 45, 0], [2, 5, 6],
                              ["gaussian", "flat_top", "const"], [0.035, 0.005, 0]])
    e.update(kw)
    return e


def test_cats_wigner(cfg, tmp_path):
    from mmlab.experiments.qubit_cavity.single_mode_cats_wigner_tomography import WignerTomography1ModeCatExperiment
    x = make(WignerTomography1ModeCatExperiment, cfg, respond=noisy, **cats(tmp_path))
    d = x.acquire()
    assert d["alpha"].shape == (2,) and d["avgi"].shape == (2,) and d["i0"].shape == (2, 2, REPS)
    assert np.allclose(d["avgi"], d["i0"][:, 0, :].mean(axis=1))                 # avgi = the first (cat-prep) read
    p, man = x.prog, cfg.device.manipulate
    qch, mch, sch = p._ch(p.qubit_chs), p._ch(p.man_ch), p._ch(p.f0g1_ch)
    a = -1.0j
    assert p.get_pulse_param("displace", "gain") == pytest.approx(int(1 / 0.001 / 1.764162781524843 / 0.1) * G,
                                                                  abs=1e-6)
    assert p.get_pulse_param("displace", "phase") == pytest.approx(np.degrees(np.angle(a)) % 360, abs=1e-3)
    assert p.get_pulse_param("displace", "total_length") == pytest.approx(0.4, abs=3e-3)
    assert p.get_pulse_param("displace_pre", "phase") == pytest.approx(30, abs=1e-3)
    assert p.get_pulse_param("displace_pre", "gain") == pytest.approx(2000 * G, abs=1e-6)
    # prepulse line ids: 2 qubit, 5 sideband (gen 0, not the readout gen 5), 6 manipulate (zero-gain const played)
    pre = with_prefix(p, "pre")
    assert [p.pulses[n].gen_chs[0] for n in pre] == [qch, sch, mch] and sch == 0
    assert p.get_pulse_param(pre[1], "length") == pytest.approx(0.6, abs=3e-3)
    assert p.get_pulse_param(pre[1], "phase") == pytest.approx(45, abs=1e-3)
    assert p.get_pulse_param(pre[2], "gain") == 0
    s = steps(p)
    i = next(k for k, st in enumerate(s) if st[0] == "P" and st[1] == "displace_pre")
    rev = man.revival_time[0]
    assert s[i:i + 4] == [("P", "displace_pre", 0), ("P", "hpi_qubit", 0), ("D", pytest.approx(rev)),
                          ("P", "hpi_qubit", 0)]
    assert s[i + 4:i + 9] == [("D", 0.01), ("P", "readout", 0), ("D", 2.0), ("D", 0), ("P", "displace", 0)]
    assert pulses_on(p, qch).count("hpi_qubit") == 4
    with pytest.raises(KeyError, match="xpts"):                                  # v1's analyze reads data['xpts']
        x.analyze()


@pytest.mark.parametrize("bad, exc, match", [(dict(optpulse=True), NotImplementedError, "add_opt_pulse"),
                                             (dict(cavity_name=1), IndexError, ""),
                                             (dict(pre_sweep_pulse=[[1], [1], [0], [0], [4], ["const"], [0]]),
                                              Exception, "storage_in"),
                                             (dict(pre_sweep_pulse=[[1], [1], [0], [0], [7], ["const"], [0]]),
                                              ValueError, "line id")])
def test_cats_wigner_dead_paths(cfg, tmp_path, bad, exc, match):
    from mmlab.experiments.qubit_cavity.single_mode_cats_wigner_tomography import WignerTomography1ModeCatExperiment
    x = make(WignerTomography1ModeCatExperiment, cfg, **cats(tmp_path, **bad))
    with pytest.raises(exc, match=match):
        x.acquire()


# ---- transduction/fock_decoder ----------------------------------------------------------------------------------
ENV = [["multiphoton", "g0-e0", "pi", 0], ["multiphoton", "e0-f0", "pi", 0], ["multiphoton", "f0-g1", "pi", 0],
       ["storage", "M1-S3", "pi", 0]]
FOCK = dict(eta_list=[0.3, 0.9], man_no=1, env_prep_seq=ENV, encode_seq=[["qubit", "ge", "hpi", 0]],
            channel_swap_seq=[["storage", "M1-S3", "pi", 0]], parity_fast=False, readout_mode="parity",
            active_reset=False, pre_selection_reset=True, man_reset=False, storage_reset=False, dedupe_waveforms=True)


@pytest.mark.parametrize("active_reset, parity_direct", [(False, False), (True, False), (False, True)])
def test_fock_decoder(cfg, active_reset, parity_direct):
    from experiments.transduction.decoder import eta_to_swap_ratio, scale_swap_length
    from mmlab.experiments.transduction.fock_decoder import FockDecoderExperiment
    x = make(FockDecoderExperiment, cfg, respond=noisy,
             **dict(FOCK, active_reset=active_reset, parity_direct=parity_direct))
    d = x.acquire()
    n = 1 + (3 if active_reset else 0)                                            # ge, ef reset, g herald, syndrome
    assert d["read_num"] == n and d["eta_list"] == [0.3, 0.9]
    assert d["i0_0.3000"].shape == d["i0_0.9000"].shape == (REPS, n)
    p = x.prog
    assert list(p.ro_chs) == [p.adc_ch]                                           # one readout line, as v1
    check_table(p, with_prefix(p, "env_"), p.get_prepulse_creator(ENV).pulse)
    check_table(p, with_prefix(p, "enc_"), p.get_prepulse_creator([["qubit", "ge", "hpi", 0]]).pulse)
    full = p.get_prepulse_creator(FOCK["channel_swap_seq"]).pulse.tolist()
    want = scale_swap_length(full, eta_to_swap_ratio(0.9))
    check_table(p, with_prefix(p, "chan_"), want)
    assert want[2][0] < full[2][0]
    if parity_direct:
        assert with_prefix(p, "parity_") == []
        assert "hpi_qubit_ge" in [nm for nm in pulses_on(p, p._ch(p.qubit_chs))]
    else:
        check_table(p, with_prefix(p, "parity_"), p.get_parity_str(1, return_pulse=True, second_phase=180))
    x.analyze()
    assert d["even_frac"].shape == (2,) and d["counts"].shape == (2,)


def test_fock_decoder_decode_mode_raises(cfg):
    from mmlab.experiments.transduction.fock_decoder import FockDecoderExperiment
    x = make(FockDecoderExperiment, cfg, **dict(FOCK, readout_mode="decode"))
    with pytest.raises(NotImplementedError, match="decode"):
        x.acquire()


def test_process_tomo_prep_plays_in_v2_wigner(cfg):
    """transduction/process_tomo has no program: measure_set queues the 1-mode Wigner with the compiled channel_prep as
    pre_sweep_pulse (prepulse=True, raw table). That table plays row by row in the v2 port."""
    from experiments.transduction.sequences import channel_prep
    from mmlab.dual_rail_base import MM_dual_rail_base
    from mmlab.experiments.qubit_cavity.single_mode_wigner_tomography import WignerTomography1ModeExperiment
    mm = MM_dual_rail_base(cfg, SOCCFG)
    prep = channel_prep(mm, 0.33, "+", env_stor=3)
    x = make(WignerTomography1ModeExperiment, cfg, respond=noisy, alpha_list=[[0.3, 0.1]], prepulse=True,
             gate_based=False, pre_sweep_pulse=prep, measure_parity=False)
    d = x.acquire()
    assert d["avgi"].shape == (1,)
    check_table(x.prog, with_prefix(x.prog, "pre_"), prep)
