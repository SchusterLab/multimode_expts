"""Ports of the next batch of single-qubit / cavity experiments: cavity pulse probe (two v1 modules), cavity T1, cavity
mode T1 and Ramsey, the old cavity Ramsey (t2_cavity_mod), sideband length Rabi and T1, length Rabi (plain and
general), the prepulse histogram, the displacement-enhanced sideband; and mmlab.autocal.port_class for the class names
these share. Each compiles on the pinned config and acquires on MockQickSocV2; the tests check the key pulses and
sweeps against v1's intent and the data shapes v1's analysis reads. Expt keys as in configs/experiment_config.yml
(points and reps cut down)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from mmlab import config  # noqa: E402
from mmlab.experiments.qsim._v1_clock import v1_tproc_cycles  # noqa: E402
from mmlab.hw import V1_TPROC_MHZ  # noqa: E402
from mmlab.mock import MockQickSocV2  # noqa: E402
from tests.labdev.test_mmlab_core import SOCCFG, with_expt  # noqa: E402

F2 = 1 / SOCCFG.cycles2us(1)                      # v2 tProc MHz
REPS = 10
G = 1 / 32766                                     # one DAC unit as a v2 gain
# experiment_config.yml-style tables: ge pi, ef pi, f0-g1 pi (sideband line)
PREP = [[3568.47, 3425.28, 2007.54], [10964, 9530, 15000], [0, 0, 0.6164], [0, 0, 0], [2, 2, 0],
        ["g", "g", "flat_top"], [0.035, 0.035, 0.005]]
POST = [[2009.01], [15000], [0.63], [0], [0], ["flat_top"], [0.005]]
COUPLER = [[944.25], [1000], [0.316677658], [0], [1], ["flat_top"], [0.005]]


@pytest.fixture(scope="module")
def cfg():
    return config.pinned()


def noisy(n, reads, _rng=np.random.default_rng(1)):
    return [_rng.normal(100, 30, size=(n * nr, 2)) for nr in reads]


def make(cls, cfg, respond=None, **expt):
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


def v2_wait(t0, dt, n):
    """A swept wait as the ports build it: v1 tProc cycles for start and step, the step snapped to the v2 cycle."""
    t0, dt = round(t0 * V1_TPROC_MHZ) / V1_TPROC_MHZ, round(dt * V1_TPROC_MHZ) / V1_TPROC_MHZ
    return np.round(t0 * F2) / F2 + np.round(dt * F2) / F2 * np.arange(n)


def v2_wait_plain(t0, dt, n):
    """A swept wait as mmlab _sweeps.wait_sweep builds it from the labelled start and step (the T1 ports)."""
    return np.round(t0 * F2) / F2 + np.round(dt * F2) / F2 * np.arange(n)


def reads(active_reset, pre_selection_reset=True):
    return 1 + (2 + pre_selection_reset if active_reset else 0)   # ge + ef reset (+ g herald) + final


# ---- mmlab.autocal.port_class -----------------------------------------------------------------------------------
def test_port_class_shared_names():
    from mmlab.autocal import BARE_NAMES, port_class
    # three ports define PulseProbeSpectroscopyExperiment; the bare name (autocal's qubit.ge_spec) is single_qubit's
    assert port_class("PulseProbeSpectroscopyExperiment").__module__ == \
        "mmlab.experiments.single_qubit.pulse_probe_spectroscopy"
    assert set(BARE_NAMES) == {"PulseProbeSpectroscopyExperiment"}
    for mod in ("single_qubit.pulse_cavity_probe_readout", "qubit_cavity.displace_pulse_probe"):
        assert port_class(f"{mod}.PulseProbeSpectroscopyExperiment").__module__ == f"mmlab.experiments.{mod}"
    # CavityRamseyExperiment: in full, t2_cavity (autocal); bare, the module v1's experiments.<Name> is (t2_cavity_mod)
    assert port_class("single_qubit.t2_cavity.CavityRamseyExperiment").__module__ == \
        "mmlab.experiments.single_qubit.t2_cavity"
    import experiments
    v1 = experiments.CavityRamseyExperiment.__module__.removeprefix("experiments.")
    assert port_class("CavityRamseyExperiment").__module__ == f"mmlab.experiments.{v1}"


# ---- pulse_cavity_probe_readout (manipulate-line probe) ------------------------------------------------------------
@pytest.mark.parametrize("qubit_drive", [False, True])
def test_pulse_cavity_probe_readout(cfg, qubit_drive):
    from mmlab.experiments.single_qubit.pulse_cavity_probe_readout import PulseProbeSpectroscopyExperiment
    x = make(PulseProbeSpectroscopyExperiment, cfg, respond=noisy, start=4990, step=0.5, expts=11, gain=2000,
             length=1.0, qubit=0, qubit_drive=qubit_drive)
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (11,), k
    assert np.allclose(d["xpts"], 4990 + 0.5 * np.arange(11))
    p = x.prog
    mch, qch = p._ch(p.man_ch), p._ch(p.qubit_chs)
    assert pulses_on(p, mch) == ["probe"]
    assert p.pulses["probe"].gen_chs == [mch] == [3]
    assert np.allclose(par(p, "probe", "freq"), d["xpts"], atol=1e-3)
    assert p.get_pulse_param("probe", "gain") == pytest.approx(2000 * G, abs=1e-6)
    assert p.get_pulse_param("probe", "length") == pytest.approx(1.0, abs=3e-3)
    assert pulses_on(p, qch) == (["pi_qubit_ge"] if qubit_drive else [])
    x.analyze()


# ---- qubit_cavity/displace_pulse_probe ---------------------------------------------------------------------------
DISP_PROBE = dict(start=3560, step=0.1, expts=11, length=1.0, gain=2000, sigma=0.1, wait_qubit=False, qubit=0,
                  cavity_drive=True, cavity_name=0, cavity_gain=4000, cavity_length=1.0, cavity_pulse=[False, 0.1])


@pytest.mark.parametrize("cavity", ["off", "const", "gauss"])
def test_displace_pulse_probe(cfg, cavity):
    from mmlab.experiments.qubit_cavity.displace_pulse_probe import PulseProbeSpectroscopyExperiment
    e = dict(DISP_PROBE, cavity_drive=cavity != "off", cavity_pulse=[cavity == "gauss", 0.1])
    x = make(PulseProbeSpectroscopyExperiment, cfg, respond=noisy, **e)
    d = x.acquire()
    assert d["avgi"].shape == (11,) and np.allclose(d["xpts"], 3560 + 0.1 * np.arange(11))
    p = x.prog
    qch, mch = p._ch(p.qubit_chs), p._ch(p.man_ch)
    assert pulses_on(p, qch) == ["probe"]
    assert np.allclose(par(p, "probe", "freq"), d["xpts"], atol=1e-3)
    assert p.get_pulse_param("probe", "length") == pytest.approx(1.0, abs=3e-3)          # flat_top plateau
    assert p.get_pulse_param("probe", "gain") == pytest.approx(2000 * G, abs=1e-6)
    if cavity == "off":
        assert pulses_on(p, mch) == []
    else:
        assert pulses_on(p, mch) == ["cavity_drive"]
        assert p.get_pulse_param("cavity_drive", "freq") == pytest.approx(cfg.device.manipulate.f_ge[0], abs=1e-3)
        assert p.get_pulse_param("cavity_drive", "gain") == pytest.approx(4000 * G, abs=1e-6)
        want = 0.4 if cavity == "gauss" else 1.0                                       # 4 sigma, or cavity_length
        assert p.get_pulse_param("cavity_drive", "total_length") == pytest.approx(want, abs=3e-3)
    x.analyze()


def test_displace_pulse_probe_wait_qubit(cfg):
    from mmlab.experiments.qubit_cavity.displace_pulse_probe import PulseProbeSpectroscopyExperiment
    x = make(PulseProbeSpectroscopyExperiment, cfg, **dict(DISP_PROBE, wait_qubit=True))
    with pytest.raises(ValueError, match="cycles_add_to_R"):
        x.acquire()


# ---- t1_cavity ----------------------------------------------------------------------------------------------------
T1CAV = dict(start=0, step=15, expts=6, cavity_prepulse=[True, 300, 1.5], f0g1_prep=True,
             f0g1_param=[2009, 15000, 0.634341, 0.005], resolved_pi=False, cavity=1, qubit=0, normalize=False)


def test_t1_cavity(cfg):
    from mmlab.experiments.single_qubit.t1_cavity import T1CavityExperiment
    x = make(T1CavityExperiment, cfg, respond=noisy, **T1CAV)
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (6,), k
    p = x.prog
    assert np.allclose(p.get_time_param("wait", "t", as_array=True), np.round(15 * F2) / F2 * np.arange(6), atol=1e-6)
    sch, qch, mch = p._ch(p.f0g1_ch), p._ch(p.qubit_chs), p._ch(p.man_ch)
    assert pulses_on(p, qch) == ["pi_qubit_ge", "pi_qubit_ef"]
    assert pulses_on(p, sch) == ["f0g1_pi_test", "f0g1_pi_test"]                    # swap in, swap out
    assert p.get_pulse_param("f0g1_pi_test", "freq") == pytest.approx(2009, abs=1e-3)
    assert p.get_pulse_param("f0g1_pi_test", "length") == pytest.approx(0.634341, abs=3e-3)
    assert p.get_pulse_param("f0g1_pi_test", "total_length") == pytest.approx(0.634341 + 4 * 0.005, abs=5e-3)
    assert pulses_on(p, mch) == ["cavity_prepulse"]
    assert p.get_pulse_param("cavity_prepulse", "freq") == pytest.approx(cfg.device.manipulate.f_ge[0], abs=1e-3)
    assert p.get_pulse_param("cavity_prepulse", "length") == pytest.approx(1.5, abs=3e-3)
    x.analyze()


@pytest.mark.parametrize("bad, match", [(dict(resolved_pi=True), "resolved_pi"),
                                        (dict(f0g1_param=[2009, 15000, 0.634341]), "f0g1_param"),
                                        (dict(cavity=0), "cavity")])
def test_t1_cavity_v1_dead_paths(cfg, bad, match):
    from mmlab.experiments.single_qubit.t1_cavity import T1CavityExperiment
    x = make(T1CavityExperiment, cfg, **dict(T1CAV, **bad))
    with pytest.raises((ValueError, NotImplementedError), match=match):
        x.acquire()


# ---- t1_cavity_mode ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mode, readout, active_reset", [("manipulate", "map", False), ("storage", "parity", True),
                                                         ("manipulate", "parity", False)])
def test_cavity_mode_t1(cfg, mode, readout, active_reset):
    from mmlab.experiments.single_qubit.t1_cavity_mode import CavityModeT1Experiment
    x = make(CavityModeT1Experiment, cfg, respond=noisy, start=0.5, step=20, expts=7, mode=mode, readout=readout,
             fock=1, storage_mode_idx=2, man_mode_no=1, active_reset=active_reset, pre_selection_reset=True,
             man_reset=False, storage_reset=False)
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (7,), k
    assert d["idata"].shape == (7 * REPS * reads(active_reset),)
    p = x.prog
    assert np.allclose(p.get_time_param("wait", "t", as_array=True), v2_wait_plain(0.5, 20, 7), atol=1e-6)
    if readout == "map":
        assert p.post_str == p.prep_str[::-1]
    else:
        assert p.post_str[-3:] == p.get_parity_str(1, second_phase=180)
        if mode == "storage":
            assert p.post_str[0] == p.prep_str[-1]                                    # the swap back to M1
    x.analyze()


# ---- t2_cavity_mode ----------------------------------------------------------------------------------------------
def mode_ramsey(**kw):
    e = dict(start=0.5, step=1.0, expts=7, ramsey_freq=0.3, mode="manipulate", man_mode_idx=1, man_mode_no=1,
             storage_mode_idx=2, active_reset=False)
    e.update(kw)
    return e


def ramsey_phases(step_deg, n, offset=0.0, sign=1):
    return np.mod(offset + sign * (abs(step_deg) % 360) * np.arange(n), 360)


@pytest.mark.parametrize("mode", ["manipulate", "storage", "coupler"])
def test_cavity_mode_ramsey(cfg, mode):
    from mmlab.experiments.single_qubit.t2_cavity_mode import CavityModeRamseyExperiment
    e = mode_ramsey(mode=mode, coupler_pulse=COUPLER, ramsey_freq=-0.3 if mode == "storage" else 0.3)
    x = make(CavityModeRamseyExperiment, cfg, respond=noisy, **e)
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (7,), k
    assert d["idata"].shape == (7 * REPS,)
    p = x.prog
    assert np.allclose(p.get_time_param("wait", "t", as_array=True), v2_wait(0.5, 1.0, 7), atol=1e-6)
    rch = p.ramsey_ch
    first = p.first_half[0] if mode != "coupler" else COUPLER[0]
    assert rch == (p._ch(p.f0g1_ch) if mode == "manipulate" else p._ch(p.flux_low_ch if first[0] < 1800 else
                                                                         p.flux_high_ch))
    names = pulses_on(p, rch)
    assert names[-1] == "ramsey_2"                                     # the second half, last on the Ramsey line
    assert p.get_pulse_param("ramsey_2", "freq") == pytest.approx(first[0], abs=1e-3)
    sign = -1 if mode == "storage" else 1
    assert np.allclose(np.mod(par(p, "ramsey_2", "phase"), 360), ramsey_phases(360 * 0.3, 7, sign=sign), atol=1e-3)
    x.analyze()


def test_cavity_mode_ramsey_echoes(cfg):
    """CPMG: two echoes, end segments tau/4, middle tau/2 (each in v1 tProc cycles, then snapped)."""
    from mmlab.experiments.single_qubit.t2_cavity_mode import CavityModeRamseyExperiment
    x = make(CavityModeRamseyExperiment, cfg, **mode_ramsey(mode="storage", echoes=2))
    d = x.acquire()
    assert d["avgi"].shape == (7,)
    p = x.prog
    assert np.allclose(p.get_time_param("wait", "t", as_array=True), v2_wait(0.5 / 4, 1.0 / 4, 7), atol=1e-6)
    assert np.allclose(p.get_time_param("wait_echo0", "t", as_array=True), v2_wait(0.5 / 2, 1.0 / 2, 7), atol=1e-6)
    assert np.allclose(p.get_time_param("wait_echo1", "t", as_array=True), v2_wait(0.5 / 4, 1.0 / 4, 7), atol=1e-6)


def test_cavity_mode_ramsey_phase_sweep_and_cycle(cfg):
    from mmlab.experiments.single_qubit.t2_cavity_mode import CavityModeRamseyExperiment
    # sweep='phase': fixed wait, the phase steps by phase_step from phase_offset; xpts is that phase
    x = make(CavityModeRamseyExperiment, cfg, respond=noisy, **mode_ramsey(sweep="phase", phase_offset=30))
    d = x.acquire()
    assert np.allclose(d["xpts"], 30 + 360 / 7 * np.arange(7))
    p = x.prog
    assert p.waits["end"] == pytest.approx(round(0.5 * V1_TPROC_MHZ) / V1_TPROC_MHZ)
    assert np.allclose(np.mod(par(p, "ramsey_2", "phase"), 360), ramsey_phases(360 / 7, 7, offset=30), atol=1e-3)
    x.analyze()
    # phase_cycle: two programs, offset and offset + 180, v1's difference signal
    x = make(CavityModeRamseyExperiment, cfg, respond=noisy, **mode_ramsey(phase_cycle=True))
    d = x.acquire()
    assert {"avgi_0", "avgi_180", "idata_0", "idata_180"} <= set(d)
    assert np.allclose(d["avgi"], (d["avgi_0"] - d["avgi_180"]) / 2)
    assert np.mod(par(x.prog, "ramsey_2", "phase")[0], 360) == pytest.approx(180, abs=1e-3)


def test_cavity_mode_ramsey_f0g1_override_and_phase_line(cfg):
    from mmlab.experiments.single_qubit.t2_cavity_mode import CavityModeRamseyExperiment
    f0 = float(cfg.device.multiphoton.pi["fn-gn+1"].frequency[0])
    x = make(CavityModeRamseyExperiment, cfg, **mode_ramsey(f0g1_freq=f0 + 0.25))
    x.acquire()
    p = x.prog
    assert p.get_pulse_param("ramsey_2", "freq") == pytest.approx(f0 + 0.25, abs=1e-3)
    assert float(p.cfg.device.multiphoton.pi["fn-gn+1"].frequency[0]) == pytest.approx(f0)   # restored
    # storage, phase_on_flux=False: v1 writes the sideband line's phase, so the flux replay keeps the table's phase
    x = make(CavityModeRamseyExperiment, cfg, **mode_ramsey(mode="storage", phase_on_flux=False))
    x.acquire()
    p = x.prog
    assert p.phase_ch != p.ramsey_ch
    assert np.ndim(p.get_pulse_param("ramsey_2", "phase")) == 0


def test_cavity_mode_ramsey_mid_pulse_on_ramsey_line(cfg):
    from mmlab.experiments.single_qubit.t2_cavity_mode import CavityModeRamseyExperiment
    x = make(CavityModeRamseyExperiment, cfg, **mode_ramsey(mid_pulse=[["multiphoton", "f0-g1", "pi", 0]]))
    with pytest.raises(ValueError, match="Ramsey channel"):
        x.acquire()


# ---- t2_cavity_mod -----------------------------------------------------------------------------------------------
def cav_mod(**kw):
    e = dict(start=0.01, step=0.05, expts=7, ramsey_freq=3.7, active_reset=False, parity_meas=False, man_mode_no=1,
             man_idx=1, storage_ramsey=[False, 2, True], man_ramsey=[False, 1], coupler_ramsey=False,
             echoes=[False, 0], prepulse=False, postpulse=False, gate_based=False, pre_sweep_pulse=PREP,
             post_sweep_pulse=POST, user_defined_pulse=[False, 2009.03, 15000, 0.005, 0.6275, 0],
             custom_coupler_pulse=COUPLER)
    e.update(kw)
    return e


def test_t2_cavity_mod_storage(cfg):
    """Storage Ramsey: the M{man_idx}-S2 swap, again on the flux line with the swept phase; postpulse plays the
    prepulse table (v1, kept); parity through play_parity_pulse."""
    from mmlab.experiments.single_qubit.t2_cavity_mod import CavityRamseyExperiment
    x = make(CavityRamseyExperiment, cfg, respond=noisy,
             **cav_mod(storage_ramsey=[True, 2, True], prepulse=True, postpulse=True, parity_meas=True))
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (7,), k
    assert d["idata"].shape == (7 * REPS,)
    p = x.prog
    assert np.allclose(p.get_time_param("wait", "t", as_array=True), v2_wait(0.01, 0.05, 7), atol=1e-6)
    f_swap = p.get_prepulse_creator([["storage", "M1-S2", "pi", 0]]).pulse[0][0]
    assert p.flux_ch == p._ch(p.flux_high_ch if f_swap > 1000 else p.flux_low_ch)
    assert pulses_on(p, p.flux_ch)[-1] == "ramsey_2_flux"
    assert p.get_pulse_param("ramsey_2_flux", "freq") == pytest.approx(f_swap, abs=1e-3)
    ph = par(p, "ramsey_2_flux", "phase")
    assert np.allclose(np.mod(ph, 360), np.mod(360 * 3.7 * 0.05 * np.arange(7), 360), atol=1e-3)
    qnames = pulses_on(p, p._ch(p.qubit_chs))
    assert len([n for n in qnames if n.startswith("post_")]) == 2                  # the two qubit rows of PREP
    assert qnames[-2:] == ["hpi_qubit_ge", qnames[-1]] and qnames[-1].startswith("hpi_qubit_ge_ph")
    assert p.get_pulse_param(qnames[-1], "phase") == pytest.approx(180, abs=1e-3)
    assert [n for n in pulses_on(p, p._ch(p.f0g1_ch)) if n.startswith("post_")]   # PREP's f0-g1 row, again
    x.analyze()


def test_t2_cavity_mod_user_and_man(cfg):
    """man_ramsey with the user pulse on the sideband line (experiment_config.yml's user_defined_pulse): the sideband
    line's last pulse before the wait is the ['man', 'M1', 'pi'] row, so that row replays twice after the wait, with
    the swept phase (v1, kept)."""
    from mmlab.experiments.single_qubit.t2_cavity_mod import CavityRamseyExperiment
    x = make(CavityRamseyExperiment, cfg, **cav_mod(man_ramsey=[True, 1]))
    x.cfg.expt.user_defined_pulse[0] = True
    x.acquire()
    p = x.prog
    sch = p._ch(p.f0g1_ch)
    man_row = p.get_prepulse_creator([["man", "M1", "pi", 0]]).pulse
    assert p._ch(man_row[4][0]) == sch == p.cavity_ch
    names = pulses_on(p, sch)
    assert names[0] == "user_test" and names[-2:] == ["ramsey_2_cav", "ramsey_2_cav"]
    assert p.get_pulse_param("user_test", "length") == pytest.approx(0.6275, abs=3e-3)       # flat_top
    assert p.get_pulse_param("ramsey_2_cav", "freq") == pytest.approx(man_row[0][0], abs=1e-3)
    ph = par(p, "ramsey_2_cav", "phase")
    assert np.allclose(np.mod(ph, 360), np.mod(360 * 3.7 * 0.05 * np.arange(7), 360), atol=1e-3)


@pytest.mark.parametrize("bad, exc", [(dict(echoes=[True, 1], storage_ramsey=[True, 2, True]), NotImplementedError),
                                      (dict(), ValueError),                    # no phase-update line
                                      (dict(user_defined_pulse=[True, 1, 1, 0.01, 0, 5]), ValueError)])
def test_t2_cavity_mod_v1_dead_paths(cfg, bad, exc):
    from mmlab.experiments.single_qubit.t2_cavity_mod import CavityRamseyExperiment
    x = make(CavityRamseyExperiment, cfg, **cav_mod(**bad))
    with pytest.raises(exc):
        x.acquire()


# ---- sideband_general --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("active_reset", [False, True])
def test_sideband_general(cfg, active_reset):
    from mmlab.experiments.single_qubit.sideband_general import SidebandGeneralExperiment
    x = make(SidebandGeneralExperiment, cfg, respond=noisy, start=0.007, step=0.05, expts=6,
             flux_drive=["low", 349.125, 3000], gain=2500, prepulse=True, postpulse=True,
             active_reset=active_reset, pre_selection_reset=True, man_reset=False, storage_reset=False,
             update_post_pulse_phase=[True, 1.07], pre_sweep_pulse=PREP, post_sweep_pulse=[r[:] for r in POST])
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps"):
        assert d[k].shape == (6,), k
    n = reads(active_reset)
    assert d["idata"].shape == ((6, REPS * n) if active_reset else (0,))
    p, last = x.prog, 0.007 + 0.05 * 5
    assert x.cfg.expt.flux_drive == ["low", 349.125, 2500]                         # v1 overwrote flux_drive[2]
    assert x.cfg.expt.post_sweep_pulse[3][-1] == pytest.approx(last * 1.07 * 360)
    (flux,) = [nm for nm in p.pulses if nm.startswith("flux")]
    assert p.pulses[flux].gen_chs == [p._ch(p.flux_low_ch)]
    assert p.get_pulse_param(flux, "freq") == pytest.approx(349.125, abs=1e-3)
    assert p.get_pulse_param(flux, "gain") == pytest.approx(2500 * G, abs=1e-6)
    assert p.get_pulse_param(flux, "length") == pytest.approx(last, abs=3e-3)
    (post,) = [nm for nm in p.pulses if nm.startswith("post")]
    assert p.get_pulse_param(post, "phase") == pytest.approx((last * 1.07 * 360) % 360, abs=1e-3)
    x.analyze()


# ---- sideband_t1_general -----------------------------------------------------------------------------------------
def test_sideband_t1_general(cfg):
    from mmlab.experiments.single_qubit.sideband_t1_general import SidebandT1GeneralExperiment
    e = dict(start=0.007, step=20, expts=6, prepulse=True, postpulse=True, active_reset=False, pre_sweep_pulse=PREP,
             post_sweep_pulse=POST)
    x = make(SidebandT1GeneralExperiment, cfg, respond=noisy, **e)
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (6,), k
    p = x.prog
    assert [nm.split("_")[0][:4] for nm in p.pulses if nm.startswith(("pre", "post"))] == ["pre2", "pre2", "pre0",
                                                                                            "post"]
    # the idle time of the last point, between the prepulse and the postpulse
    delays = [m.t for m in p.macro_list if type(m).__name__ == "Delay"]
    assert any(np.isclose(t, 0.007 + 20 * 5) for t in delays if np.ndim(t) == 0 and not isinstance(t, str))
    x.analyze()


# ---- length_rabi --------------------------------------------------------------------------------------------------
LENRABI = dict(start=0.01, step=0.01, expts=5, pulse_type="gauss", checkZZ=False, checkEF=False, pulse_ge=True,
               repeat_time=1, pre_pulse=False)


@pytest.mark.parametrize("ptype, check_ef, gain", [("gauss", False, None), ("const", False, 3000),
                                                   ("gauss", True, None)])
def test_length_rabi(cfg, ptype, check_ef, gain):
    from mmlab.experiments.single_qubit.length_rabi import LengthRabiExperiment
    e = dict(LENRABI, pulse_type=ptype, checkEF=check_ef, repeat_time=2)
    if gain is not None:
        e["gain"] = gain
    x = make(LengthRabiExperiment, cfg, respond=noisy, **e)
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (5,), k
    p, last, q = x.prog, 0.05, 0
    pp = cfg.device.qubit.pulses
    f = cfg.device.qubit.f_ef[q] if check_ef else cfg.device.qubit.f_ge[q]
    g = gain if gain is not None else (pp.pi_ef.gain[q] if check_ef else pp.pi_ge.gain[q])
    assert p.get_pulse_param("pi_test", "freq") == pytest.approx(f, abs=1e-3)
    assert p.get_pulse_param("pi_test", "gain") == pytest.approx(g * G, abs=1e-6)
    want = 4 * last if ptype == "gauss" else last                    # Gaussian: sigma = length, 4 sigma long
    assert p.get_pulse_param("pi_test", "total_length") == pytest.approx(want, abs=3e-3)
    names = pulses_on(p, p._ch(p.qubit_chs))
    assert names == (["pi_qubit_ge", "pi_test", "pi_test", "pi_qubit_ge"] if check_ef else ["pi_test", "pi_test"])
    x.analyze()


@pytest.mark.parametrize("bad", [dict(checkZZ=True), dict(pre_pulse=True), dict(pulse_type="flat_top")])
def test_length_rabi_unported(cfg, bad):
    from mmlab.experiments.single_qubit.length_rabi import LengthRabiExperiment
    with pytest.raises((NotImplementedError, ValueError)):
        make(LengthRabiExperiment, cfg, **dict(LENRABI, **bad)).acquire()


# ---- length_rabi_general -----------------------------------------------------------------------------------------
LRG = dict(start=0.007, step=0.025, expts=5, gain=4000, ramp_sigma=0.005, freq=3425.5564, use_arb_waveform=False,
           pi_ge_before=True, pi_ef_before=True, pi_ge_after=True, prepulse=False, pre_sweep_pulse=PREP)


@pytest.mark.parametrize("v1_clock", [True, False])
def test_length_rabi_general(cfg, v1_clock):
    from mmlab.experiments.single_qubit.length_rabi_general import LengthRabiGeneralExperiment
    x = make(LengthRabiGeneralExperiment, cfg, respond=noisy, v1_length_clock=v1_clock, **LRG)
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (5,), k
    assert np.allclose(d["xpts"], 0.007 + 0.025 * np.arange(5))
    p, qch, last = x.prog, x.prog._ch(x.prog.qubit_chs), 0.007 + 0.025 * 4
    assert pulses_on(p, qch) == ["pi_qubit_ge", "pi_qubit_ef", "pi_test", "pi_qubit_ge"]
    assert p.get_pulse_param("pi_test", "freq") == pytest.approx(3425.5564, abs=1e-3)
    assert p.get_pulse_param("pi_test", "gain") == pytest.approx(4000 * G, abs=1e-6)
    if v1_clock:      # v1: tProc cycles in the generator's registers, 7.7 % long
        plateau = SOCCFG.cycles2us(v1_tproc_cycles(last), gen_ch=qch)
        sigma = SOCCFG.cycles2us(v1_tproc_cycles(0.005), gen_ch=qch)
        assert plateau / last == pytest.approx(430.08 / 399.36, rel=0.03)
    else:
        plateau, sigma = last, 0.005
    assert p.get_pulse_param("pi_test", "length") == pytest.approx(plateau, abs=3e-3)
    assert p.get_pulse_param("pi_test", "total_length") == pytest.approx(plateau + 6 * sigma, abs=4e-3)
    x.analyze()


@pytest.mark.parametrize("bad", [dict(use_arb_waveform=True), dict(active_reset=True)])
def test_length_rabi_general_unported(cfg, bad):
    from mmlab.experiments.single_qubit.length_rabi_general import LengthRabiGeneralExperiment
    with pytest.raises(NotImplementedError):
        make(LengthRabiGeneralExperiment, cfg, **dict(LRG, **bad)).acquire()


# ---- single_shot_prepulse ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("active_reset", [False, True])
def test_histogram_prepulse(cfg, active_reset):
    from mmlab.experiments.single_qubit.single_shot_prepulse import HistogramPrepulseExperiment
    x = make(HistogramPrepulseExperiment, cfg, active_reset=active_reset, pre_selection_reset=True, man_reset=False,
             storage_reset=False, prepulse=True, gate_based=False, pre_sweep_pulse=PREP)
    d = x.acquire()
    assert set(d) == {"I", "Q"} and d["I"].shape == (REPS * reads(active_reset),)
    p = x.prog
    assert [nm.split("_")[0] for nm in pulses_on(p, p._ch(p.qubit_chs)) if nm.startswith("pre_")] == ["pre"] * 2


def test_histogram_prepulse_gate_based(cfg):
    """Gate-based prepulse: custom_pulse_with_preloaded_wfm (tests/labdev/test_mmlab_waveforms.py has the details)."""
    from mmlab.experiments.single_qubit.single_shot_prepulse import HistogramPrepulseExperiment
    x = make(HistogramPrepulseExperiment, cfg, active_reset=False, prepulse=True, gate_based=True,
             pre_sweep_pulse=[["qubit", "ge", "pi", 0]])
    x.acquire()
    p = x.prog
    assert [nm for nm in pulses_on(p, p._ch(p.qubit_chs)) if nm.startswith("pre_gate_based_")] != []


# ---- qubit_cavity/displacement_enhanced_sideband -----------------------------------------------------------------
DES = dict(start=0.007, step=0.01, expts=4, hadamard=[True, 180], wait=[9666, 0.3], ramp_sigma=0.005, cavity_name=0,
           cavity_disp_pulse=[True, 0.2, 2, 0.00011054078943213358, 10], qubit_ge_prep=True)


@pytest.mark.parametrize("v1_clock", [True, False])
def test_displacement_enhanced_sideband(cfg, v1_clock):
    from mmlab.experiments.qubit_cavity.displacement_enhanced_sideband import DisplacementEnhancedSidebandExperiment
    x = make(DisplacementEnhancedSidebandExperiment, cfg, respond=noisy, v1_length_clock=v1_clock, **DES)
    d = x.acquire()
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (4,), k
    p, last = x.prog, 0.007 + 0.01 * 3
    qch, mch = p._ch(p.qubit_chs), p._ch(p.man_ch)
    assert pulses_on(p, qch) == ["pi_ge0", "pi2", "pi_test", "pi2_2"]
    assert pulses_on(p, mch) == ["disp", "disp_back"]
    pi = cfg.device.qubit.pulses.pi_ge
    assert p.get_pulse_param("pi2", "total_length") == pytest.approx(4 * pi.sigma[0] / 2, abs=3e-3)
    assert p.get_pulse_param("pi2", "gain") == pytest.approx(pi.gain[0] * G, abs=1e-6)
    assert p.get_pulse_param("pi2_2", "phase") == pytest.approx(180, abs=1e-3)
    assert p.get_pulse_param("pi_test", "freq") == pytest.approx(cfg.device.qubit.f_ge[0] + 0.3, abs=1e-3)
    assert p.get_pulse_param("pi_test", "phase") == pytest.approx(90, abs=1e-3)
    assert p.get_pulse_param("pi_test", "gain") == pytest.approx(9666 * G, abs=1.5 * G)   # flat_top: even ramp gain
    plateau = SOCCFG.cycles2us(v1_tproc_cycles(last), gen_ch=qch) if v1_clock else last
    assert p.get_pulse_param("pi_test", "length") == pytest.approx(plateau, abs=3e-3)
    man_gain = int(2 / 0.00011054078943213358)
    assert p.get_pulse_param("disp", "gain") == pytest.approx(man_gain * G, abs=1e-6)
    assert p.get_pulse_param("disp", "freq") == pytest.approx(cfg.device.manipulate.f_ge[0], abs=1e-3)
    assert p.get_pulse_param("disp_back", "phase") == pytest.approx(190, abs=1e-3)
    x.analyze()
