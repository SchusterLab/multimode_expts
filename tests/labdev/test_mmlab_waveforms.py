"""mmlab base waveform features, offline (qick 0.2.450, the BF5 v2 image description, MockQickSocV2): the gate-based
prepulse (custom_pulse_with_preloaded_wfm), optimal-control waveforms (npz rows and inline I/Q tables through
load_opt_ctrl_pulse + custom_pulse(waveform_preload=)), add_preloaded_flat_top, long pulses, the envelope-memory check,
and the port paths that use them (single shot with a gate-based prepulse, Wigner and state tomography with an inline
I/Q table, the cavity Ramsey replay of an opt_cont pulse)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from experiments.MM_base import prepulse_creator2
from mmlab import config
from mmlab.base import EnvelopeMemoryError, MMProgramV2
from mmlab.mock import MockQickSocV2
from tests.labdev.test_mmlab_core import SOCCFG, with_expt

FULL = 32766
REPS = 10
REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def cfg():
    return config.pinned()


def played(prog):
    """[(pulse name, gen, t)] in program order (one shot)."""
    return [(m.name, m.ch, m.t) for m in prog.macro_list if type(m).__name__ == "Pulse"]


def steps(prog):
    """[('P', name) | ('D', t)] in program order: pulses and delay_auto calls."""
    out = []
    for m in prog.macro_list:
        if type(m).__name__ == "Pulse":
            out.append(("P", m.name))
        elif type(m).__name__ == "Delay":
            out.append(("D", m.t))
    return out


def length(prog, name):
    return float(prog.get_pulse_param(name, "total_length"))


class Table(MMProgramV2):
    """Plays cfg.expt.table through cfg.expt.method (custom_pulse or custom_pulse_with_preloaded_wfm)."""
    def _initialize(self, cfg):
        self.MM_base_initialize()

    def _body(self, cfg):
        self.reset_and_sync()
        getattr(self, cfg.expt.method)(cfg, cfg.expt.table, prefix="t_")
        self.measure_wrapper()


# ---- gate-based prepulse (custom_pulse_with_preloaded_wfm) ------------------------------------------------------------
DEFAULT_GATES = yaml.safe_load((REPO / "configs" / "experiment_config.yml").read_text())[
    "HistogramPrepulseExperiment"]["pre_sweep_pulse"]


def test_gate_based_prepulse_default_table(cfg):
    """The default HistogramPrepulse table: ge, ef, f0-g1, M1-S1, M1-S1, f0-g1, ef, ge; each at the reference time,
    10 ns sync after; v1's envelopes (pi_ge sigma for every qubit gauss, manipulate.ramp_sigma 6-sigma on flux)."""
    from mmlab.experiments.single_qubit.single_shot_prepulse import HistogramPrepulseExperiment
    x = HistogramPrepulseExperiment.__new__(HistogramPrepulseExperiment)
    x.cfg = with_expt(cfg, active_reset=False, prepulse=True, gate_based=True, pre_sweep_pulse=DEFAULT_GATES,
                      preloaded_pulses=False, use_arb_waveform=False)
    x.soccfg = SOCCFG
    x.im = {x.cfg.aliases.soc: MockQickSocV2(SOCCFG)}
    d = x.acquire()
    assert d["I"].shape == (REPS,)
    p = x.prog
    table = p.get_prepulse_creator(DEFAULT_GATES).pulse
    pre = [(n, ch, t) for n, ch, t in played(p) if n.startswith("pre_gate_based_")]
    assert len(pre) == len(table[0]) == 8
    qch, sb, flux = p._ch(p.qubit_ch), p._ch(p.f0g1_ch), p._ch(p.flux_low_ch)
    assert [ch for _, ch, _ in pre] == [qch, qch, sb, flux, flux, sb, qch, qch]
    assert all(t == 0 for _, _, t in pre)
    ramp = float(cfg.device.manipulate.ramp_sigma)
    for (name, ch, _), j in zip(pre, range(8)):
        assert p.get_pulse_param(name, "freq") == pytest.approx(float(table[0][j]), abs=1e-3)
        assert p.get_pulse_param(name, "gain") == pytest.approx(float(table[1][j]) / FULL, abs=1.5 / FULL)
        if ch == qch:            # v1: the pi_qubit_ge envelope for every gauss row (pi_ge sigma, 4 sigma)
            assert p.pulses[name].params["envelope"] == p.pulses["pi_qubit_ge"].params["envelope"]
            assert length(p, name) == pytest.approx(4 * p.pi_ge_sigma_us, abs=3e-3)
        else:                    # flat top: ramps + plateau
            assert p.get_pulse_param(name, "length") == pytest.approx(float(table[2][j]), abs=3e-3)
            sigma = ramp if ch == flux else float(table[6][j])
            assert length(p, name) == pytest.approx(6 * sigma + float(table[2][j]), abs=6e-3)
    # each pulse is followed by the 10 ns sync, none before
    s = steps(p)
    k = s.index(("P", pre[0][0]))
    assert s[k:k + 16] == [x for n, _, _ in pre for x in (("P", n), ("D", 0.01))]
    # the two M1-S1 pulses share one envelope; the two f0-g1 pulses too
    assert p.pulses[pre[3][0]].params["envelope"] == p.pulses[pre[4][0]].params["envelope"]
    assert p.pulses[pre[2][0]].params["envelope"] == p.pulses[pre[5][0]].params["envelope"]


def test_preloaded_wfm_v1_line_codes_and_const_rows(cfg):
    """v1 translates the table's gen number by role: 3 -> flux_high, 4 -> manipulate. Zero-gain const rows play as
    pulses unless sync_zero_const (default False, as v1)."""
    m = cfg.device.manipulate.f_ge[0]
    table = [[m, 0, 500.0], [100, 0, 200], [0.2, 0.3, 0.1], [0, 0, 45], [4, 3, 1], ["const", "const", "flat_top"],
             [0, 0, 0.02]]
    p = Table(SOCCFG, with_expt(cfg, method="custom_pulse_with_preloaded_wfm", table=table))
    pre = [(n, ch) for n, ch, _ in played(p) if n.startswith("t_")]
    assert [ch for _, ch in pre] == [p._ch(p.man_ch), p._ch(p.flux_high_ch), p._ch(p.flux_low_ch)]
    assert [length(p, n) for n, _ in pre[:2]] == pytest.approx([0.2, 0.3], abs=3e-3)
    # flat_top on flux: v1's pi_m1si envelope (manipulate.ramp_sigma), not the row's 0.02
    ramp = float(cfg.device.manipulate.ramp_sigma)
    assert length(p, pre[2][0]) == pytest.approx(6 * ramp + 0.1, abs=6e-3)
    assert p.get_pulse_param(pre[2][0], "phase") == pytest.approx(45)


def test_preloaded_wfm_refusals(cfg):
    q = cfg.device.qubit
    table = [[q.f_ge[0]], [1000], [0], [0], [2], ["gauss"], [0.035]]
    with pytest.raises(NotImplementedError, match="initialize_pulse_registers"):
        Table(SOCCFG, with_expt(cfg, method="custom_pulse_with_preloaded_wfm", table=table, preloaded_pulses=True))
    with pytest.raises(NotImplementedError, match="pi_f0g1_arb"):
        Table(SOCCFG, with_expt(cfg, method="custom_pulse_with_preloaded_wfm", table=table, use_arb_waveform=True))
    bad = [r[:] for r in table]
    bad[4] = [5]
    with pytest.raises(ValueError, match="line"):
        Table(SOCCFG, with_expt(cfg, method="custom_pulse_with_preloaded_wfm", table=bad))
    bad = [r[:] for r in table]
    bad[5] = [["opt_cont", "fock", "1"]]
    with pytest.raises(ValueError, match="opt_cont"):
        Table(SOCCFG, with_expt(cfg, method="custom_pulse_with_preloaded_wfm", table=bad))


# ---- optimal control ----------------------------------------------------------------------------------------------
def opt_npz(path, n=200, t_ns=400.0):
    t = np.linspace(0, t_ns, n)
    rng = np.random.default_rng(3)
    d = dict(times=t, I_q=rng.normal(0, 1e-3, n), Q_q=rng.normal(0, 2e-3, n), I_c=np.sin(t / 50) * 4e-3,
             Q_c=np.cos(t / 70) * 1e-3)
    np.savez(path, **d)
    return d


def iq_table(n=150, t_us=0.6):
    t = np.linspace(0, t_us, n)
    return dict(times=t.tolist(), I_c=(0.9 * np.sin(np.pi * t / t_us)).tolist(), Q_c=(0.3 * t / t_us).tolist(),
                I_q=(0.5 * np.cos(3 * t)).tolist(), Q_q=(-0.8 * t / t_us).tolist())


def expected(prog, ch, times_us, i, q, normalise):
    """v1's resampling, written independently: np.interp on samples 0..n-1 of n = spc * cycles(times[-1])."""
    g = SOCCFG["gens"][ch]
    maxv, spc = g["maxv"] * g["maxv_scale"] - 1, g["samps_per_clk"]
    n = spc * prog.us2cycles(times_us[-1], gen_ch=ch)
    x = np.linspace(0, n, len(times_us))
    i, q = np.asarray(i, float), -np.asarray(q, float)
    if normalise:
        s = max(np.abs(i).max(), np.abs(q).max())
        i, q = i / s, q / s
    return np.round(maxv * np.interp(np.arange(n), x, i)), np.round(maxv * np.interp(np.arange(n), x, q))


def env_data(prog, ch, name):
    return prog.envelopes[ch]["envs"][name]["data"]


def test_opt_cont_npz_rows_share_one_envelope(cfg, tmp_path):
    d = opt_npz(tmp_path / "fock1.npz")
    c = with_expt(cfg, method="custom_pulse")
    c.device.optimal_control.fock["1"].filename = str(tmp_path / "fock1.npz")
    creator = prepulse_creator2(c)
    for _ in range(2):
        creator.optimal_control(["fock", "1", [0, 0]])
    table = creator.pulse.tolist()
    c.expt.table = table
    p = Table(SOCCFG, c)
    pre = [(n, ch, t) for n, ch, t in played(p) if n.startswith("t_")]
    qch, mch = p._ch(p.qubit_ch), p._ch(p.man_ch)
    assert [ch for _, ch, _ in pre] == [qch, mch, qch, mch]
    assert p.pulses[pre[0][0]].params["envelope"] == p.pulses[pre[2][0]].params["envelope"]       # loaded once
    i, q = expected(p, qch, d["times"] * 1e-3, d["I_q"], d["Q_q"], normalise=True)
    data = env_data(p, qch, p.pulses[pre[0][0]].params["envelope"])
    assert np.array_equal(data[:, 0], i) and np.array_equal(data[:, 1], q)
    assert np.abs(data).max() <= FULL - 1                                   # normalised to maxv - 1
    oc = c.device.optimal_control.fock["1"]
    assert p.get_pulse_param(pre[0][0], "gain") == pytest.approx(oc.gain[0] / FULL, abs=1e-4)
    assert p.get_pulse_param(pre[1][0], "freq") == pytest.approx(oc.frequency[1], abs=1e-3)
    # no sync after the qubit row: the manipulate row starts with it
    s = steps(p)
    k = s.index(("P", pre[0][0]))
    assert s[k:k + 3] == [("P", pre[0][0]), ("P", pre[1][0]), ("D", 0.01)]


class OptCtrl(MMProgramV2):
    def _initialize(self, cfg):
        self.MM_base_initialize()
        self.names = self.load_opt_ctrl_pulse(cfg.expt.opt_pulse, cfg.expt.IQ_table)

    def _body(self, cfg):
        self.custom_pulse(cfg, self.get_prepulse_creator(cfg.expt.opt_pulse).pulse.tolist(), prefix="oc_",
                          waveform_preload=self.names)
        self.measure_wrapper()


def test_load_opt_ctrl_pulse_samples_and_scaling(cfg):
    """v1: I/Q resampled onto the generator's samples, Q negated, times maxv*maxv_scale - 1, NOT normalised."""
    iq = iq_table()
    opt = [["optimal_control", "fock", "1", [0, 0]]]
    p = OptCtrl(SOCCFG, with_expt(cfg, opt_pulse=opt, IQ_table=iq))
    cav, qb = p.names
    assert cav == "fock_1_man" and qb == "fock_1_qb"
    qch, mch = p._ch(p.qubit_ch), p._ch(p.man_ch)
    t = np.asarray(iq["times"])
    for ch, name, i, q in ((mch, cav, iq["I_c"], iq["Q_c"]), (qch, qb, iq["I_q"], iq["Q_q"])):
        ei, eq = expected(p, ch, t, i, q, normalise=False)
        data = env_data(p, ch, name)
        assert np.array_equal(data[:, 0], ei) and np.array_equal(data[:, 1], eq)
    assert np.abs(env_data(p, mch, cav)[:, 0]).max() == pytest.approx(0.9 * (FULL - 1), abs=2)   # peak 0.9: not rescaled
    oc = cfg.device.optimal_control.fock["1"]
    pl = [(n, ch) for n, ch, _ in played(p) if n.startswith("oc_")]
    assert [ch for _, ch in pl] == [qch, mch]
    assert [p.pulses[n].params["envelope"] for n, _ in pl] == [qb, cav]
    assert p.get_pulse_param(pl[0][0], "gain") == pytest.approx(oc.gain[0] / FULL, abs=1e-4)
    assert p.get_pulse_param(pl[1][0], "gain") == pytest.approx(oc.gain[1] / FULL, abs=1e-4)
    assert length(p, pl[0][0]) == pytest.approx(0.6, abs=3e-3)
    p.acquire_iq(MockQickSocV2(SOCCFG))
    # a second load of the same slot gets new names (v1 reused the name and leaked memory)
    q2 = OptCtrl(SOCCFG, with_expt(cfg, opt_pulse=opt, IQ_table=iq))
    assert q2.load_opt_ctrl_pulse(opt, iq) == ["fock_1_1_man", "fock_1_1_qb"]


def test_waveform_preload_checks(cfg):
    opt = [["optimal_control", "fock", "1", [0, 0]]]

    class Bad(OptCtrl):
        def _body(self, cfg):
            self.custom_pulse(cfg, self.get_prepulse_creator(cfg.expt.opt_pulse).pulse.tolist(),
                              waveform_preload=self.names[:1])

    with pytest.raises(ValueError, match="does not match"):
        Bad(SOCCFG, with_expt(cfg, opt_pulse=opt, IQ_table=iq_table()))
    with pytest.raises(ValueError, match="IQ_table is None"):
        OptCtrl(SOCCFG, with_expt(cfg, opt_pulse=opt, IQ_table=None))
    with pytest.raises(ValueError, match="exceeds"):         # v1 does not normalise: a peak above 1 is out of range
        big = iq_table()
        big["I_q"] = [3 * v for v in big["I_q"]]
        OptCtrl(SOCCFG, with_expt(cfg, opt_pulse=opt, IQ_table=big))


# ---- preloaded flat top ---------------------------------------------------------------------------------------------
def test_add_preloaded_flat_top_alias_and_cycles(cfg):
    class P(MMProgramV2):
        def _initialize(self, cfg):
            self.MM_base_initialize()
            self.n = [self.add_preloaded_flat_top(1, "pft_a", 0.5, 0.005),
                      self.add_preloaded_flat_top(1, "pft_b", 0.5, 0.005)]
            self.add_pulse(ch=1, name="pa", style="arb", envelope="pft_b", freq=500, phase=0, gain=0.5)

        def _body(self, cfg):
            self.pulse(ch=1, name="pa", t=0)
            self.measure_wrapper()

    p = P(SOCCFG, with_expt(cfg))
    s_cyc, f_cyc = p.us2cycles(0.005, gen_ch=1), p.us2cycles(0.5, gen_ch=1)
    assert p.n == [6 * s_cyc + f_cyc] * 2
    envs = p.envelopes[1]["envs"]
    assert envs["pft_a"] is envs["pft_b"]                              # one block of memory, two names
    assert p.envelopes[1]["next_addr"] == (6 * s_cyc + f_cyc) * 16
    assert length(p, "pa") == pytest.approx((6 * s_cyc + f_cyc) / 399.36, abs=1e-6)
    with pytest.raises(ValueError, match="already defined"):
        p.add_preloaded_flat_top(1, "pft_a", 0.2, 0.005)
    p.acquire_iq(MockQickSocV2(SOCCFG))


# ---- long pulses --------------------------------------------------------------------------------------------------
class Long(MMProgramV2):
    def _initialize(self, cfg):
        self.MM_base_initialize()
        e = cfg.expt
        self.h = self.register_long_pulse(self.man_ch, e.f, e.gain, e.rise)
        self.h2 = self.register_long_pulse(self.man_ch, e.f, e.gain, e.rise, name="other")

    def _body(self, cfg):
        self.delay_auto(0.1)
        self.play_long_pulse(self.h, cfg.expt.flat)
        self.delay_auto()
        self.measure_wrapper()


def test_long_pulse_longer_than_an_envelope(cfg):
    """400 us flat (159744 cycles, 39x one envelope): rise, 3 back-to-back const chunks, fall, at t='auto'."""
    f, gain, rise, flat = cfg.device.manipulate.f_ge[0], 5001, 0.04, 400.0
    p = Long(SOCCFG, with_expt(cfg, f=f, gain=gain, rise=rise, flat=flat))
    mch, h = p._ch(p.man_ch), p.h
    assert (h.ch, h.gain_arb, h.gain_const, h.sigma_us, h.freq_reg) == (mch, 5001, 2500, 0.02, f)
    seq = [(n, t) for n, ch, t in played(p) if ch == mch and not n.startswith("phrst")]
    names = [n for n, _ in seq]
    assert names[0] == "long_pulse_rise" and names[-1] == "long_pulse_fall"
    chunks = names[1:-1]
    cyc_total = p.us2cycles(flat, gen_ch=mch)
    cycles = [int(c.removeprefix("long_pulse_const")) for c in chunks]
    assert len(cycles) == 3 and sum(cycles) == cyc_total and max(cycles) <= 65000
    assert all(t == "auto" for _, t in seq)                              # back to back on the line
    sigma_cyc = p.us2cycles(0.02, gen_ch=mch)
    total = sum(length(p, n) for n in names)
    assert total == pytest.approx((4 * sigma_cyc + cyc_total) / 399.36, abs=1e-6)
    assert total > SOCCFG["gens"][mch]["maxlen"] / 16 / 399.36
    assert p.get_pulse_param("long_pulse_rise", "gain") == pytest.approx(5001 / FULL, abs=1e-6)
    assert p.get_pulse_param(chunks[0], "gain") == pytest.approx(2500 / FULL, abs=1e-6)
    assert p.get_pulse_param(chunks[0], "phase") == 0
    # rise and fall envelopes: the two halves of one 4-sigma Gaussian, shared by both handles
    assert p.pulses["other_rise"].params["envelope"] == p.pulses["long_pulse_rise"].params["envelope"]
    rise_env = env_data(p, mch, p.pulses["long_pulse_rise"].params["envelope"])[:, 0]
    fall_env = env_data(p, mch, p.pulses["long_pulse_fall"].params["envelope"])[:, 0]
    assert len(rise_env) == len(fall_env) == 2 * sigma_cyc * 16
    assert np.array_equal(rise_env, fall_env[::-1]) and rise_env[-1] == rise_env.max()
    p.acquire_iq(MockQickSocV2(SOCCFG))


def test_long_pulse_refusals(cfg):
    f = cfg.device.manipulate.f_ge[0]
    with pytest.raises(ValueError, match="rise_time too small"):
        Long(SOCCFG, with_expt(cfg, f=f, gain=100, rise=0.001, flat=1.0))

    class Twice(Long):
        def _initialize(self, cfg):
            self.MM_base_initialize()
            self.register_long_pulse(self.man_ch, 5000, 100, 0.04)
            self.register_long_pulse(self.man_ch, 5000, 100, 0.04)

    with pytest.raises(ValueError, match="already registered"):
        Twice(SOCCFG, with_expt(cfg, f=f, gain=100, rise=0.04, flat=1.0))
    p = Long(SOCCFG, with_expt(cfg, f=f, gain=100, rise=0.04, flat=0.0))   # no plateau: rise + fall only
    assert [n for n, ch, _ in played(p) if n.startswith("long_pulse")] == ["long_pulse_rise", "long_pulse_fall"]


# ---- envelope memory ---------------------------------------------------------------------------------------------
def test_envelope_overflow_names_the_pulses(cfg):
    """Preloaded flat tops of 6 us and 5 us on the flux line need 38432 + 32032 samples of 65536: refused while
    building, naming the pulse already there and the one that needed the new envelope."""
    table = [[500.0, 600.0], [1000, 1000], [6.0, 5.0], [0, 0], [1, 1], ["preload_flattop"] * 2, [0.005, 0.005]]
    with pytest.raises(EnvelopeMemoryError) as err:
        Table(SOCCFG, with_expt(cfg, method="custom_pulse", table=table))
    msg = str(err.value)
    assert "generator 1" in msg and "65536" in msg
    assert "'t_1_" in msg and "custom_pulse row 1" in msg              # the new envelope's pulse
    assert "pulses ['t_1_" in msg                                       # the pulse using the envelope already there
    # the same plateau twice (other frequency) fits: one envelope, two pulses
    table[2][1] = 6.0
    p = Table(SOCCFG, with_expt(cfg, method="custom_pulse", table=table))
    (_, size, users), = [b for b in p.envelope_usage(1) if len(b[2]) == 2]
    assert size == (6 * p.us2cycles(0.005, gen_ch=1) + p.us2cycles(6.0, gen_ch=1)) * 16


def test_envelope_overflow_long_opt_ctrl(cfg):
    """An inline I/Q table longer than the envelope memory (12 us: the manipulate line, loaded first) is refused, by name."""
    iq = iq_table(n=400, t_us=12.0)
    with pytest.raises(EnvelopeMemoryError, match="load_opt_ctrl_pulse fock/1 \\(man line\\)"):
        OptCtrl(SOCCFG, with_expt(cfg, opt_pulse=[["optimal_control", "fock", "1", [0, 0]]], IQ_table=iq))


# ---- port paths ----------------------------------------------------------------------------------------------------
def make(cfg, cls, **expt):
    x = cls.__new__(cls)
    x.cfg = with_expt(cfg, **expt)
    x.soccfg = SOCCFG
    x.im = {x.cfg.aliases.soc: MockQickSocV2(SOCCFG, respond=lambda n, reads: [
        np.full((n * r, 2), -10 ** 6, dtype=np.int64) for r in reads])}
    return x


def test_wigner_inline_opt_pulse(cfg):
    from mmlab.experiments.qubit_cavity.single_mode_wigner_tomography import WignerTomography1ModeExperiment
    opt = [["optimal_control", "fock", "1", [0, 0]]]
    x = make(cfg, WignerTomography1ModeExperiment, alpha_list=[[0.3, 0.0]], prepulse=False, opt_pulse=opt,
             IQ_table=iq_table())
    x.acquire()
    p = x.prog
    assert p.waveforms_opt_ctrl == ["fock_1_man", "fock_1_qb"] and p.waveforms_opt_ctrl_prepulse is None
    pl = [(n, ch) for n, ch, _ in played(p) if p.pulses[n].params.get("envelope") in p.waveforms_opt_ctrl]
    assert [ch for _, ch in pl] == [p._ch(p.qubit_ch), p._ch(p.man_ch)]
    s = [n for n, _, _ in played(p)]
    assert s.index(pl[1][0]) < s.index(next(n for n in s if n.startswith("displace")))      # before the displacement


def test_wigner_inline_iq_table_in_prepulse(cfg):
    """IQ_table + an opt_cont row pair in a raw pre_sweep_pulse: the prepulse plays the inline envelopes (v1 failed)."""
    from mmlab.experiments.qubit_cavity.single_mode_wigner_tomography import WignerTomography1ModeExperiment
    oc = cfg.device.optimal_control.fock["1"]
    pre = [[oc.frequency[0], oc.frequency[1]], [oc.gain[0], oc.gain[1]], [0, 0], [0, 0], [2, 3],
           [["opt_cont", "fock", "1"], ["opt_cont", "fock", "1"]], [0, 0]]
    x = make(cfg, WignerTomography1ModeExperiment, alpha_list=[[0.3, 0.0]], prepulse=True, gate_based=False,
             pre_sweep_pulse=pre, IQ_table=iq_table())
    x.acquire()
    p = x.prog
    assert p.waveforms_opt_ctrl_prepulse == ["fock_1_man", "fock_1_qb"]
    pl = [n for n, _, _ in played(p) if n.startswith("pre_")]
    assert [p.pulses[n].params["envelope"] for n in pl] == ["fock_1_qb", "fock_1_man"]


def test_state_tomography_inline_opt_pulse(cfg):
    from mmlab.experiments.single_qubit.state_tomography_1q import StateTomography1QProgram
    opt = [["optimal_control", "fock", "1", [0, 0]]]
    p = StateTomography1QProgram(SOCCFG, with_expt(cfg, opt_pulse=opt, IQ_table=iq_table(), tomo_basis="X"))
    pl = [n for n, _, _ in played(p) if n.startswith("opt_prep_")]
    assert [p.pulses[n].params["envelope"] for n in pl] == ["fock_1_qb", "fock_1_man"]
    s = [n for n, _, _ in played(p)]
    assert s.index(pl[-1]) < s.index(next(n for n in s if n.startswith("tomo_rot_")))
    p.acquire_iq(MockQickSocV2(SOCCFG))


def test_cavity_ramsey_replays_an_opt_cont_pulse(cfg, tmp_path):
    """t2_cavity: man_ramsey replays the last pulse set up on the cavity line; here the prepulse's opt_cont row, with
    the same (once-loaded) envelope and the swept phase."""
    from mmlab.experiments.single_qubit.t2_cavity import CavityRamseyProgram
    from tests.labdev.test_port_autocal_exps import cav_ramsey, ecfg
    opt_npz(tmp_path / "fock1.npz")
    oc = cfg.device.optimal_control.fock["1"]
    pre = [[oc.frequency[0], oc.frequency[1]], [oc.gain[0], oc.gain[1]], [0, 0], [0, 0], [2, 3],
           [["opt_cont", "fock", "1"], ["opt_cont", "fock", "1"]], [0, 0]]
    e = cav_ramsey(cfg, user_defined_pulse=[False, 0, 0, 0.05, 0, 4], man_ramsey=[True, 0], prepulse=True,
                   pre_sweep_pulse=pre, expts=5)
    c = ecfg(cfg, **e)
    c.device.optimal_control.fock["1"].filename = str(tmp_path / "fock1.npz")
    p = CavityRamseyProgram(SOCCFG, c)
    mch = p._ch(p.man_ch)
    first = next(n for n, ch, _ in played(p) if n.startswith("pre") and ch == mch)
    assert p.pulses["ramsey_2_cav"].params["envelope"] == p.pulses[first].params["envelope"]
    ph = p.get_pulse_param("ramsey_2_cav", "phase", as_array=True)
    assert np.allclose(np.mod(ph, 360), np.mod(360 * 3.7 * 0.05 * np.arange(5), 360), atol=1e-3)
