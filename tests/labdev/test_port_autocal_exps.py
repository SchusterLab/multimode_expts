"""Ports of the experiments the autocal ladder (experiments/autocal) runs that had no v2 port: ParityGain, ParityFreq,
CavityRamsey, PulseProbeEFSpectroscopy, FluxSpectroscopyF0g1, ErrorAmplification2D. Each compiles on the pinned
config and acquires on MockQickSocV2; the tests check the swept pulse parameters against v1's intent and the data
shapes v1's analysis reads. Expt settings as in experiments/autocal (reps and points cut down)."""
from __future__ import annotations

import numpy as np
import pytest

from experiments.MM_base import MM_base
from mmlab import config
from mmlab.hw import V1_TPROC_MHZ
from mmlab.mock import MockQickSocV2
from tests.labdev.test_mmlab_core import SOCCFG, with_expt

F2 = 1 / SOCCFG.cycles2us(1)                      # v2 tProc MHz
REPS = 8
MAN = 1
AR = dict(active_reset=True, ef_reset=False, storage_reset=False, coupler_reset=False, pre_selection_reset=True,
          man_reset=False, use_qubit_man_reset=False, pre_selection_parity=False)


@pytest.fixture(scope="module")
def cfg():
    return config.pinned()


def ecfg(cfg, **expt):
    c = with_expt(cfg)
    c.expt.update(expt)
    return c


def make(cls, cfg, soc=None, **expt):
    x = cls.__new__(cls)
    x.cfg = ecfg(cfg, **expt)
    x.soccfg = SOCCFG
    x.im = {x.cfg.aliases.soc: soc or MockQickSocV2(SOCCFG)}
    return x


def pulses_on(prog, ch):
    return [m.name for m in prog.macro_list if type(m).__name__ == "Pulse" and m.ch == ch]


# ---- ParityGain (autocal _manipulate.PARITY_GAIN) ------------------------------------------------------------------
PARITY_GAIN = dict(start=0, step=112, expts=41, reps=REPS, rounds=1, qubit=0, qubits=[0], normalize=False,
                   single_shot=False, active_reset=False, man_reset=True, storage_reset=True, prep_e=False,
                   manipulate=MAN, displace=(True, 0.05), const_pulse=(False, 1), f0g1_cavity=0, prepulse=False,
                   pre_sweep_pulse=None, relax_delay=2500, pulse_correction=False, parity_fast=True,
                   scaling_amplitude=True, man_mode_no=MAN)


def test_parity_gain(cfg):
    from mmlab.experiments.single_qubit.parity_gain import ParityGainExperiment
    x = make(ParityGainExperiment, cfg, **PARITY_GAIN)
    d = x.acquire()
    n = PARITY_GAIN["expts"]
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (n,), k
    assert d["idata"].shape == (n * REPS,)
    assert np.allclose(d["xpts"], 112 * np.arange(n))
    p = x.prog
    g = p.get_pulse_param("cav", "gain", as_array=True)
    assert np.allclose(g, 112 * np.arange(n) / 32766, atol=1e-5)
    assert p.get_pulse_param("cav", "freq") == pytest.approx(cfg.device.manipulate.f_ge[0], abs=1e-3)
    assert p.get_pulse_param("cav", "total_length") == pytest.approx(4 * 0.05, abs=0.003)
    # parity_fast: the gn-en pi/2, the revival wait, the second pi/2 at 180 + Stark phase
    names = pulses_on(p, p._ch(p.qubit_chs))
    assert names[-2] == "hpi_qubit_ge_fast" and names[-1].startswith("hpi_qubit_ge_fast_ph")
    man = cfg.device.manipulate
    rev = man.revival_time_fast[0]
    theta = (180 + 360 * man.revival_stark_shift[0] * rev) % 360
    assert p.get_pulse_param(names[-1], "phase") == pytest.approx(theta, abs=1e-3)


def test_parity_gain_correction_and_preselection(cfg):
    from mmlab.experiments.single_qubit.parity_gain import ParityGainExperiment
    n = 6
    x = make(ParityGainExperiment, cfg, **dict(PARITY_GAIN, expts=n, pulse_correction=True, parity_fast=False, **AR))
    d = x.acquire()
    reads = 1 + MM_base.active_reset_read_num(**MM_base.get_active_reset_params(x.cfg))
    assert d["xpts"].shape == (2 * n,) and d["avgi"].shape == (2 * n,)
    assert d["idata"].shape == (2 * n * REPS * reads,)
    assert x.cfg.expt.phase_second_pulse == 0          # the second run (v1 leaves it in cfg)
    names = pulses_on(x.prog, x.prog._ch(x.prog.qubit_chs))
    assert names[-1].startswith("hpi_qubit_ge_ph")
    assert x.prog.get_pulse_param(names[-1], "phase") == pytest.approx(0, abs=1e-6)


def test_parity_gain_const_and_v1_length(cfg):
    from mmlab.experiments.single_qubit.parity_gain import ParityGainProgram
    for v1_clock, want in ((True, round(1.0 * V1_TPROC_MHZ) / 399.36), (False, 1.0)):
        c = ecfg(cfg, **dict(PARITY_GAIN, expts=3, displace=(True, 0.05), const_pulse=(True, 1.0),
                                  parity_fast=False, phase_second_pulse=180, const_v1_length_clock=v1_clock))
        p = ParityGainProgram(SOCCFG, c)
        assert p.get_pulse_param("cav", "length") == pytest.approx(want, abs=0.003)     # const wins, as v1
    with pytest.raises(ValueError):
        ParityGainProgram(SOCCFG, ecfg(cfg, **dict(PARITY_GAIN, displace=(False,), phase_second_pulse=180)))


# ---- ParityFreq (autocal _manipulate.PARITY_FREQ) ------------------------------------------------------------------
PARITY_FREQ = dict(start=4990, stop=4993, step=0.6, reps=REPS, rounds=1, qubits=[0], normalize=False, single_shot=False,
                   man_mode_no=MAN, displace=(True, 0.1, 1000), const_pulse=(False, 1), f0g1_cavity=0, prepulse=False,
                   pre_sweep_pulse=None, relax_delay=2500)


def test_parity_freq(cfg):
    from mmlab.experiments.single_qubit.parity_freq import ParityFreqExperiment
    x = make(ParityFreqExperiment, cfg, **PARITY_FREQ)
    d = x.acquire()
    xp = np.arange(4990, 4993, 0.6)
    assert np.allclose(d["xpts"], xp) and len(d["avgi"]) == len(xp) and np.ndim(d["avgi"][0]) == 0
    p = x.prog
    assert p.get_pulse_param("cav", "freq") == pytest.approx(xp[-1], abs=1e-3)
    assert p.get_pulse_param("cav", "gain") == pytest.approx(1000 / 32766, abs=1e-5)
    assert p.get_pulse_param("cav", "total_length") == pytest.approx(0.4, abs=0.003)
    # the parity table (mode 1, second phase 0): pi/2, wait, pi/2 on the qubit line
    assert len([nm for nm in pulses_on(p, p._ch(p.qubit_chs)) if not nm.startswith("phrst")]) == 2
    with pytest.raises(NotImplementedError):
        make(ParityFreqExperiment, cfg, **dict(PARITY_FREQ, single_shot=True)).acquire()


# ---- CavityRamsey (autocal _manipulate.CAV_RAMSEY via cav_ramsey_pre) -----------------------------------------------
def cav_ramsey(cfg, **kw):
    m = cfg.device.manipulate
    e = dict(start=0.01, step=0.05, expts=30, ramsey_freq=3.7, reps=REPS, rounds=1, qubits=[0], checkEF=False,
             f0g1_cavity=0, init_gf=False, active_reset=False, man_reset=True, storage_reset=True, parity_meas=True,
             man_mode_no=MAN, storage_ramsey=[False, 2, True], man_ramsey=[False, 0], coupler_ramsey=False,
             echoes=[False, 0], prepulse=False, postpulse=False, gate_based=False, pre_sweep_pulse=[],
             post_sweep_pulse=[], prep_e_first=True, relax_delay=2500, man_idx=0,
             user_defined_pulse=[True, m.f_ge[0], 10, m.displace_sigma[0], 0, 4],
             custom_coupler_pulse=[[944.25], [1000], [0.316677658], [0], [1], ["flat_top"], [0.005]])
    e.update(kw)
    return e


def test_cavity_ramsey_autocal(cfg):
    from mmlab.experiments.single_qubit.t2_cavity import CavityRamseyExperiment
    e = cav_ramsey(cfg)
    x = make(CavityRamseyExperiment, cfg, **e)
    d = x.acquire()
    n = e["expts"]
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (n,), k
    assert d["idata"].shape == (n * REPS,)
    assert np.allclose(d["xpts"], 0.01 + 0.05 * np.arange(n))
    p = x.prog
    # wait: v1 tProc cycles (round(t * 430.08)), snapped to the v2 cycle
    w = p.get_time_param("wait", "t", as_array=True)
    t0, dt = round(0.01 * V1_TPROC_MHZ) / V1_TPROC_MHZ, round(0.05 * V1_TPROC_MHZ) / V1_TPROC_MHZ
    assert np.allclose(w, np.round(t0 * F2) / F2 + np.round(dt * F2) / F2 * np.arange(n), atol=1e-6)
    # the user displacement twice on the manipulate line, the second with the swept phase
    mch = p._ch(p.man_ch)
    assert [nm for nm in pulses_on(p, mch) if not nm.startswith("phrst")] == ["user_test", "ramsey_2_cav"]
    assert p.get_pulse_param("user_test", "phase") == 0
    ph = p.get_pulse_param("ramsey_2_cav", "phase", as_array=True)
    assert np.allclose(np.mod(ph, 360), np.mod(360 * 3.7 * 0.05 * np.arange(n), 360), atol=1e-3)
    for nm in ("user_test", "ramsey_2_cav"):
        assert p.get_pulse_param(nm, "freq") == pytest.approx(cfg.device.manipulate.f_ge[0], abs=1e-3)
        assert p.get_pulse_param(nm, "gain") == pytest.approx(10 / 32766, abs=1e-6)
        assert p.get_pulse_param(nm, "total_length") == pytest.approx(4 * cfg.device.manipulate.displace_sigma[0], abs=0.003)
    # qubit: ge pi first (prep_e_first), the slow pi last, no parity table
    names = pulses_on(p, p._ch(p.qubit_chs))
    assert [nm for nm in names if not nm.startswith("phrst")][-1] == "slow_pi_ge"
    sp = cfg.device.qubit.pulses.slow_pi_ge
    assert p.get_pulse_param("slow_pi_ge", "gain") == pytest.approx(sp.gain[0] / 32766, abs=1.5 / 32766)   # flat_top: odd gain -1
    assert p.get_pulse_param("slow_pi_ge", "freq") == pytest.approx(cfg.device.qubit.f_ge[0], abs=1e-3)
    out = x.analyze()                                     # v1's RamseyFitting on the v2 data
    assert "xpts" in out


def test_cavity_ramsey_storage_replay(cfg):
    """storage_ramsey[2]: the storage swap again on the flux line with the swept phase; parity measurement."""
    from mmlab.experiments.single_qubit.t2_cavity import CavityRamseyProgram
    e = cav_ramsey(cfg, user_defined_pulse=[False, 0, 0, 0.05, 0, 4], storage_ramsey=[True, 2, True], expts=10,
                   **AR)
    p = CavityRamseyProgram(SOCCFG, ecfg(cfg, **e))
    stor = p.creator_table
    assert p.phase_ch == p.flux_ch == int(stor[4][-1])
    assert p.get_pulse_param("ramsey_2_flux", "freq") == pytest.approx(stor[0][-1], abs=1e-3)
    assert p.get_pulse_param("ramsey_2_flux", "gain") == pytest.approx(stor[1][-1] / 32766, abs=1.5 / 32766)
    ph = p.get_pulse_param("ramsey_2_flux", "phase", as_array=True)
    assert np.allclose(np.mod(ph, 360), np.mod(360 * 3.7 * 0.05 * np.arange(10), 360), atol=1e-3)
    assert "slow_pi_ge" not in p.pulses


def test_cavity_ramsey_coupler_and_flat_user(cfg):
    """coupler_ramsey: the phase goes to the flux line; the flat-top user pulse on the manipulate line is replayed at
    its own phase 0 (v1: only the phase-update line's phase register is written)."""
    from mmlab.experiments.single_qubit.t2_cavity import CavityRamseyProgram
    m = cfg.device.manipulate
    e = cav_ramsey(cfg, coupler_ramsey=True, expts=5, user_defined_pulse=[True, m.f_ge[0], 500, 0.01, 0.5, 4])
    p = CavityRamseyProgram(SOCCFG, ecfg(cfg, **e))
    assert p.phase_ch == p.flux_ch == 1
    assert p.get_pulse_param("user_test", "length") == pytest.approx(0.5, abs=0.003)
    assert p.get_pulse_param("ramsey_2_cav", "phase") == 0
    ph = p.get_pulse_param("ramsey_2_flux", "phase", as_array=True)
    assert np.allclose(np.mod(ph, 360), np.mod(360 * 3.7 * 0.05 * np.arange(5), 360), atol=1e-3)
    assert p.get_pulse_param("ramsey_2_flux", "freq") == pytest.approx(944.25, abs=1e-3)
    assert [ch for ch, _ in p.second] == [1, p._ch(p.man_ch)]


def test_cavity_ramsey_refusals(cfg):
    from mmlab.experiments.single_qubit.t2_cavity import CavityRamseyProgram
    with pytest.raises(NotImplementedError):
        CavityRamseyProgram(SOCCFG, ecfg(cfg, **cav_ramsey(cfg, echoes=[True, 1])))
    with pytest.raises(ValueError):          # no phase-update line (v1 AttributeError)
        CavityRamseyProgram(SOCCFG, ecfg(cfg, **cav_ramsey(cfg, user_defined_pulse=[False, 0, 0, 0.05, 0, 4])))


# ---- PulseProbeEFSpectroscopy (autocal _qubit.EFSPEC) -------------------------------------------------------------
EFSPEC = dict(step=0.05, expts=60, reps=REPS, rounds=1, length=1, gain=100, qubit_f=False, qubit=0, cavity_drive=False,
              wait_qubit=False, relax_delay=500)


@pytest.mark.parametrize("qubit_f", [False, True])
def test_pulse_probe_ef(cfg, qubit_f):
    from mmlab.experiments.single_qubit.pulse_probe_ef_spectroscopy import PulseProbeEFSpectroscopyExperiment
    start = cfg.device.qubit.f_ef[0] - 1.5
    x = make(PulseProbeEFSpectroscopyExperiment, cfg, **dict(EFSPEC, start=start, qubit_f=qubit_f))
    del x.cfg.expt["qubits"]                               # as EFSPEC: `qubit` only
    d = x.acquire()
    n = EFSPEC["expts"]
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (n,), k
    p = x.prog
    f = p.get_pulse_param("probe", "freq", as_array=True)
    assert np.allclose(f, start + 0.05 * np.arange(n), atol=1e-3) and np.allclose(d["xpts"], f, atol=1e-3)
    assert p.get_pulse_param("probe", "gain") == pytest.approx(100 / 32766, abs=1e-5)
    assert p.get_pulse_param("readout_ph0", "phase") == 0                            # v1's own readout, phase 0
    want = ["pi_qubit_ge"] + (["pi_qubit_ef"] if qubit_f else []) + ["probe", "pi_qubit_ge"]
    assert pulses_on(p, p._ch(p.qubit_chs)) == want
    assert pulses_on(p, p.res_ch) == ["readout_ph0"]
    out = x.analyze(fit=True)
    assert "spec_f0" in out and set(x.estimates) == {"amps", "avgi", "avgq"}


# ---- FluxSpectroscopyF0g1 (autocal _storage.STOR_SPEC via stor_spec_pre), on the offline labdev station ------------
def test_flux_spectroscopy_on_station():
    from mmlab.experiments.single_qubit.rf_flux_spectroscopy_f0g1 import FluxSpectroscopyF0g1Experiment
    from mmlab.station import LabdevStation
    st = LabdevStation.offline()
    cfg = st.hardware_cfg
    ds = st.ds_storage
    freq, gain, length = ds.get_freq("M1-S4"), ds.get_gain("M1-S4"), ds.get_pi("M1-S4")
    line = "low" if freq < 1800 else "high"
    x = FluxSpectroscopyF0g1Experiment.__new__(FluxSpectroscopyF0g1Experiment)
    x.cfg, x.soccfg, x.im = with_expt(cfg), st.soccfg, st.im
    n = 7
    pre = [[cfg.device.qubit.f_ge[0]], [cfg.device.qubit.pulses.pi_ge.gain[0]], [0], [0], [2], ["gauss"],
           [cfg.device.qubit.pulses.pi_ge.sigma[0]]]
    x.cfg.expt.update(dict(start=freq - 0.24, step=0.08, expts=n, reps=REPS, qubit=[0], flux_drive=[line, 1, gain, length],
                           prepulse=True, postpulse=True, pre_sweep_pulse=pre, post_sweep_pulse=pre,
                           active_reset=False, relax_delay=500))
    del x.cfg.expt["qubits"]
    touched = []

    class Watch:                                              # any use of a peripheral is recorded
        def __init__(self, name):
            self.name = name

        def __getattr__(self, k):
            touched.append((self.name, k))
            raise AssertionError(f"{self.name}.{k} used")
    st.yoko_coupler, st.yoko_jpa, st.jpa_pump = Watch("yoko_coupler"), Watch("yoko_jpa"), Watch("jpa_pump")
    d = x.acquire()
    assert touched == []                                      # v1 sets no instrument in this experiment
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert d[k].shape == (n,), k
    assert d["idata"].shape == (0,)                           # shots only with active reset, as v1
    p = x.prog
    ch = p._ch(p.flux_low_ch if line == "low" else p.flux_high_ch)
    assert p.rf_ch == ch
    assert p.get_pulse_param("rf", "freq") == pytest.approx(d["xpts"][-1], abs=1e-3)
    assert p.get_pulse_param("rf", "gain") == pytest.approx(gain / 32766, abs=1e-5)
    v1_len = round(length * V1_TPROC_MHZ) / (1 / SOCCFG.cycles2us(1, gen_ch=ch))
    assert p.get_pulse_param("rf", "length") == pytest.approx(v1_len, abs=0.003)
    assert pulses_on(p, ch) == ["rf"]


def test_flux_spectroscopy_int_line_and_reset(cfg):
    from mmlab.experiments.single_qubit.rf_flux_spectroscopy_f0g1 import FluxSpectroscopyF0g1Experiment
    x = make(FluxSpectroscopyF0g1Experiment, cfg, start=1000, step=0.5, expts=2, qubit=[0], flux_drive=[1, 1, 3000, 5],
             prepulse=False, postpulse=False, active_reset=True, flux_v1_length_clock=False, reps=REPS)
    d = x.acquire()
    assert x.prog.rf_ch == 1                                   # v1 gen 1 (DAC 21) is v2 gen 1
    assert x.prog.get_pulse_param("rf", "length") == pytest.approx(5, abs=0.003)
    reads = 1 + MM_base.active_reset_read_num()                # v1: active_reset() with its defaults
    assert d["idata"].shape == (2, REPS * reads)


# ---- ErrorAmplification2D (autocal _ladder.N1MAP / _n1_kw) --------------------------------------------------------
def n1map(cfg, sb="f0-g1", **kw):
    from experiments.autocal._ladder import N1_HALF, N1_LEN
    mp = cfg.device.multiphoton["pi"]["fn-gn+1"]
    n = int(sb[1])
    f, L = float(mp["frequency"][n]), float(mp["length"][n])
    e = dict(reps=REPS, rounds=1, qubit=0, qubits=[0], active_reset=False, man_reset=True, storage_reset=True,
             relax_delay=2500, man_no=MAN, pulse_name="pi", n_pulses=[1], phase_step_deg=0.0, y_param="length",
             transition=sb, pulse_type=["multiphoton", sb, "pi", 0], start=f - N1_HALF, step=2 * N1_HALF / 8, expts=9,
             y_values=[round(r * L, 4) for r in N1_LEN[:3]])
    e.update(kw)
    return e


def test_error_amplification_2d(cfg):
    from mmlab.experiments.single_qubit.error_amplification_2d import ErrorAmplification2DExperiment
    e = n1map(cfg)
    x = make(ErrorAmplification2DExperiment, cfg, **e)
    d = x.acquire()
    assert d["avgi"].shape == (1, 3, 9) and d["amp"].shape == (1, 3, 9)
    assert np.allclose(d["x_pts"], e["start"] + e["step"] * np.arange(9))
    assert np.allclose(d["y_pts"], e["y_values"]) and list(d["N_pts"]) == [1]
    p = x.prog
    f = p.get_pulse_param("test_0", "freq", as_array=True)
    assert np.allclose(f, d["x_pts"], atol=1e-3)
    assert p.get_pulse_param("test_0", "length") == pytest.approx(e["y_values"][-1], abs=0.003)   # last y
    assert pulses_on(p, p.test_ch).count("test_0") == 1
    x.cfg.device.readout.Ig, x.cfg.device.readout.Ie = [0.0], [1.0]
    out = x.analyze()
    assert out["success"].shape == (1, 3, 9) and out["best_product"].shape == (3,)


def test_error_amplification_2d_phases_and_gain(cfg):
    from mmlab.experiments.single_qubit.error_amplification_2d import ErrorAmplification2DExperiment
    e = n1map(cfg, n_pulses=[3, 4], phase_step_deg=180.0, y_param="gain", y_values=[1000, 1200])
    x = make(ErrorAmplification2DExperiment, cfg, **e)
    d = x.acquire()
    assert d["avgi"].shape == (2, 2, 9)
    p = x.prog                                                 # last program: N = 4, gain 1200
    seq = [nm for nm in pulses_on(p, p.test_ch) if nm.startswith("test_")]
    assert len(seq) == 4
    assert [p.get_pulse_param(nm, "phase") for nm in seq] == pytest.approx([0, 180, 0, 180], abs=1e-6)
    assert p.get_pulse_param(seq[0], "gain") == pytest.approx(1200 / 32766, abs=1e-5)
    with pytest.raises(ValueError):
        make(ErrorAmplification2DExperiment, cfg, **n1map(cfg, y_param="phase")).acquire()
