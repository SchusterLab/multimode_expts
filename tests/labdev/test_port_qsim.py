"""Ports: the qsim template (mmlab/experiments/qsim/qsim_base.py) and the Floquet chevron. Compile on the pinned config,
acquire on MockQickSocV2, check the played pulses (channel, frequency, gain, length, order), the readout lanes and the
data shapes the v1 analysis reads."""
from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import pytest

from experiments.MM_base import MM_base, multiphoton_prep
from mmlab import config
from mmlab.base import MMProgramV2
from mmlab.mock import MockQickSocV2
from mmlab.experiments.qsim.qsim_base import QsimExperiment, QsimProgram, QsimRProgram, readout_lane_count
from tests.labdev.test_mmlab_core import SOCCFG, with_expt

REPS = 10
FULL = 32766
BASE = dict(init_stor=0, ro_stor=0, prepulse=True, postpulse=True, init_fock=True, parity_fast=False,
            active_reset=False, swept_params=["dummy"], dummys=[0, 1])


@pytest.fixture(scope="module")
def cfg():
    return config.pinned()


def ground(n, reads):
    """Mock data: every read far below the threshold (qubit in g), so pre-selection keeps every shot."""
    return [np.full((n * r, 2), -10 ** 6, dtype=np.int64) for r in reads]


def make(cfg, cls=QsimExperiment, program=None, respond=None, **expt):
    x = cls.__new__(cls)
    x.cfg = with_expt(cfg, **dict(BASE, **expt))
    x.soccfg = SOCCFG
    x.im = {x.cfg.aliases.soc: MockQickSocV2(SOCCFG, respond=respond)}
    if program is not None:
        x._ProgramClass = program
    return x


def played(prog):
    """[(pulse name, gen)] in program order (one shot)."""
    return [(m.name, m.ch) for m in prog.macro_list if type(m).__name__ == "Pulse"]


def with_prefix(prog, prefix):
    return [n for n, _ in played(prog) if n.startswith(prefix)]


def check_table(prog, names, table):
    """The played pulses `names` are the rows of a get_prepulse_creator table, in order."""
    table = [list(r) for r in table]
    rows = [j for j in range(len(table[0])) if not (float(table[1][j]) == 0)]     # zero-gain rows are waits
    assert len(names) == len(rows)
    for name, j in zip(names, rows):
        ch = table[4][j][0] if isinstance(table[4][j], (list, tuple)) else table[4][j]
        assert prog.pulses[name].gen_chs == [int(ch)]
        assert prog.get_pulse_param(name, "freq") == pytest.approx(float(table[0][j]), abs=1e-3)
        assert prog.get_pulse_param(name, "gain") == pytest.approx(float(table[1][j]) / FULL, abs=1e-4)
        assert prog.get_pulse_param(name, "phase") == pytest.approx(float(table[3][j]) % 360, abs=1e-3)
        if table[5][j] in ("flat_top", "f"):
            assert prog.get_pulse_param(name, "length") == pytest.approx(float(table[2][j]), abs=3e-3)


# ---- lanes: readouts per shot = triggers of the compiled program, shapes as v1 ---------------------------------
@pytest.mark.parametrize("readout", ["qubit", "parity", "multiparity", "slow_pi_ge"])
@pytest.mark.parametrize("active_reset", [False, True])
def test_lanes_and_shapes(cfg, readout, active_reset):
    x = make(cfg, readout=readout, active_reset=active_reset, pre_selection_reset=active_reset, respond=ground)
    d = x.acquire()
    n = QsimProgram.readouts_per_shot(x.cfg)
    assert n == readout_lane_count(x.cfg) == x.cfg.read_num
    assert n == (2 if readout == "multiparity" else 1) + (3 if active_reset else 0)   # ge, ef reset, g herald
    assert d["avgi"].shape == (2,) and np.all(np.isfinite(d["avgi"]))
    assert len(d["idata"]) == 2 and d["idata"][0].shape == (REPS * n,)
    assert list(d["xpts"]) == [0, 1]
    assert [p for p, _ in played(x.prog)].count("readout") == n


def test_two_dimensional_sweep_shapes(cfg):
    x = make(cfg, swept_params=["a", "b"], **{"as": [1, 2, 3], "bs": [5, 6]})
    d = x.acquire()
    assert d["avgi"].shape == (3, 2) and list(d["ypts"]) == [1, 2, 3] and list(d["xpts"]) == [5, 6]
    assert len(d["idata"]) == 6


def test_pre_selection_filters_on_the_herald(cfg):
    """Herald lane (third read) in e for every shot: no shot is kept (v1 filter_shots_per_point)."""
    def herald_e(n, reads):
        a = np.full((n, reads[0], 2), -10 ** 6, dtype=np.int64)
        a[:, 2, :] = 10 ** 6
        return [a.reshape(-1, 2)]
    x = make(cfg, active_reset=True, pre_selection_reset=True, respond=herald_e)
    d = x.acquire()
    assert np.all(np.isnan(d["avgi"]))
    kept = make(cfg, active_reset=True, pre_selection_reset=True, respond=ground).acquire()
    assert np.all(np.isfinite(kept["avgi"]))


def test_parity_check_lane(cfg):
    x = make(cfg, parity_check=True, phase_second_pulse=180, active_reset=True, pre_selection_reset=False)
    d = x.acquire()
    n = x.cfg.read_num
    assert n == 1 + 2 + 1                       # parity herald, ge + ef reset, final
    assert d["parity_idata"].shape == (2, REPS)
    assert with_prefix(x.prog, "pre_parity_check_reset_") == []      # |phase| >= 90: no pi after the check


def test_parity_check_small_phase_adds_pi(cfg):
    x = make(cfg, parity_check=True, phase_second_pulse=0)
    x.acquire()
    (name,) = with_prefix(x.prog, "pre_parity_check_reset_")
    assert x.prog.get_pulse_param(name, "gain") == pytest.approx(x.prog.pi_ge_gain / FULL, abs=1e-4)
    assert [n for n, _ in played(x.prog)].count("phrst_2") == 2       # reset_and_sync twice, one declaration


# ---- preparation -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("stor", [0, 3])
def test_init_fock(cfg, stor):
    x = make(cfg, init_stor=stor, ro_stor=stor)
    x.acquire()
    p = x.prog
    seq = [["qubit", "ge", "pi", 0], ["qubit", "ef", "pi", 0], ["man", "M1", "pi", 0]]
    if stor:
        seq.append(["storage", p.floquet_row_names[stor - 1], "pi", 0])
    check_table(p, with_prefix(p, "pre_"), p.get_prepulse_creator(seq).pulse)
    post = ([["storage", p.floquet_row_names[stor - 1], "pi", 0]] if stor else []) + [["man", "M1", "pi", 0]]
    check_table(p, with_prefix(p, "post_"), p.get_prepulse_creator(post).pulse)
    names = [n for n, _ in played(p)]
    assert names.index(with_prefix(p, "pre_")[-1]) < names.index(with_prefix(p, "post_")[0]) < names.index("readout")
    assert names[-1] == "readout"


def test_multiphoton_prep(cfg):
    x = make(cfg, initial_m1_photon_number=2, initial_m2_photon_number=0)
    x.acquire()
    p = x.prog
    check_table(p, with_prefix(p, "pre_"), p.get_prepulse_creator(multiphoton_prep(x.cfg, 2, 0)).pulse)
    assert len(with_prefix(p, "pre_")) == 6


@pytest.mark.parametrize("comp", [False, True])
def test_init_man_fock_state(cfg, comp):
    x = make(cfg, init_fock=False, init_man_fock_state="2", do_crude_comp=comp)
    x.acquire()
    p = x.prog
    seq = p.prep_man_fock_state(1, "2")
    assert [s[1] for s in seq] == ["g0-e0", "e0-f0", "f0-g1", "g1-e1", "e1-f1", "f1-g2"]
    table = p.get_prepulse_creator(seq).pulse
    if comp:                                    # second f-g sideband: gain / sqrt(2) (v1 do_crude_comp, by occurrence)
        table = np.array(table, dtype=object)
        table[1, 5] = int(round(table[1, 5] / np.sqrt(2)))
    check_table(p, with_prefix(p, "pre_"), table)


def test_map_to_qubit_ge_adds_ef(cfg):
    x = make(cfg, map_to_qubit_ge=True)
    x.acquire()
    p = x.prog
    check_table(p, with_prefix(p, "post_"),
                p.get_prepulse_creator([["man", "M1", "pi", 0], ["qubit", "ef", "pi", 0]]).pulse)


def test_no_prepulse_no_postpulse(cfg):
    x = make(cfg, prepulse=False, postpulse=False)
    x.acquire()
    names = [n for n, _ in played(x.prog)]
    assert not with_prefix(x.prog, "pre_") and not with_prefix(x.prog, "post_")
    assert names[-1] == "readout" and names.count("readout") == 1


# ---- readouts ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("fast", [False, True])
def test_parity_readout(cfg, fast):
    x = make(cfg, readout="parity", parity_fast=fast)
    x.acquire()
    p = x.prog
    names = [n for n, _ in played(p)]
    first, second = names[-3], names[-2]
    man = cfg.device.manipulate
    if fast:
        assert first == "hpi_qubit_ge_fast"
        theta = (180 + 360 * man.revival_stark_shift[0] * man.revival_time_fast[0]) % 360
        assert p.get_pulse_param(second, "freq") == pytest.approx(p.f_ge_hpi_fast, abs=1e-3)
        assert p.get_pulse_param(second, "gain") == pytest.approx(p.hpi_ge_gain_fast / FULL, abs=1e-4)
    else:
        assert first == "hpi_qubit_ge"
        theta = 180
        assert p.get_pulse_param(second, "freq") == pytest.approx(p.f_ge, abs=1e-3)
        assert p.get_pulse_param(second, "gain") == pytest.approx(p.hpi_ge_gain / FULL, abs=1e-4)
    assert p.get_pulse_param(first, "phase") == 0
    assert p.get_pulse_param(second, "phase") == pytest.approx(theta, abs=1e-3)
    assert names[-1] == "readout" and not with_prefix(p, "post_")       # postpulse: no man -> qubit swap


@pytest.mark.parametrize("phase_second, cond_sec", [(180, -90), (0, 90)])
def test_multiparity_readout(cfg, phase_second, cond_sec):
    x = make(cfg, readout="multiparity", phase_second_pulse=phase_second, cond_sec_phase=cond_sec)
    d = x.acquire()
    p = x.prog
    assert d["idata"][0].shape == (REPS * 2,)
    names = [n for n, _ in played(p)]
    i = names.index("readout")
    parity = with_prefix(p, "multiparity_readout")
    # first parity (get_parity_str: hpi, wait, hpi at phase_second), readout, conditional pi, hpi, hpi (switched phase)
    assert names[i - 2:i] == parity[:2] and p.get_pulse_param(parity[1], "phase") == pytest.approx(phase_second % 360)
    assert names[i + 1:] == ["pi_qubit_ge", "hpi_qubit_ge", parity[2], "readout"]
    skip, corr = phase_second % 360, (phase_second + cond_sec) % 360
    assert p.get_pulse_param(parity[2], "phase") == pytest.approx(skip, abs=1e-3)
    copies = sorted(round(p.get_pulse_param(k, "phase"), 3) for k in p.pulses if k.startswith("hpi_qubit_ge_ph"))
    assert copies == sorted({round(skip, 3), round(corr, 3)})
    asm = p.asm()
    assert asm.count("DPORT_RD") == 1 and asm.count("WMEM_WR") == 2      # one read, kept in a register for both tests
    assert asm.count("JUMP [s15] -if(S)") + asm.count("JUMP [s15] -if(NS)") == 2
    assert ("-if(NS)" in asm) == (phase_second <= 90)


def test_wigner_readout(cfg):
    alpha = 0.8 - 0.6j
    x = make(cfg, readout="wigner", wigner_alpha=alpha, phase_second_pulse=180)
    x.acquire()
    p = x.prog
    names = [n for n, _ in played(p)]
    disp = [n for n in names if n.startswith("displace")]
    assert len(disp) == 1 and names[-4:] == [disp[0], "hpi_qubit_ge", names[-2], "readout"]
    man = cfg.device.manipulate
    a = np.conj(alpha)
    assert p.pulses[disp[0]].gen_chs == [3]
    assert p.get_pulse_param(disp[0], "freq") == pytest.approx(man.f_ge[0], abs=1e-3)
    assert p.get_pulse_param(disp[0], "gain") == pytest.approx(int(abs(a) / man.gain_to_alpha[0]) / FULL, abs=1e-4)
    assert p.get_pulse_param(disp[0], "phase") == pytest.approx((np.angle(a) * 180 / np.pi - 90) % 360, abs=1e-3)


def test_init_alpha(cfg):
    x = make(cfg, init_fock=False, init_alpha=0.5, init_stor=2, postpulse=False)
    x.acquire()
    names = [n for n, _ in played(x.prog)]
    i = [k for k, n in enumerate(names) if n.startswith("displace")]
    assert len(i) == 1 and names[i[0] + 1].startswith("pre_2_")


def test_slow_pi_ge_readout(cfg):
    x = make(cfg, readout="slow_pi_ge")
    x.acquire()
    p = x.prog
    (name,) = with_prefix(p, "slow_pi_ge_readout_")
    slow = cfg.device.qubit.pulses.slow_pi_ge
    assert p.pulses[name].gen_chs == [2]
    # flat_top: the plateau gain is halved in the register (v1 and v2), so 15 DAC units read back as 14
    assert p.get_pulse_param(name, "gain") == pytest.approx(slow.gain[0] / FULL, abs=1.01 / FULL)
    assert p.get_pulse_param(name, "length") == pytest.approx(slow.length[0], abs=3e-3)
    assert p.get_pulse_param(name, "freq") == pytest.approx(cfg.device.qubit.f_ge[0], abs=1e-3)


def test_retired_flags_refused(cfg):
    with pytest.raises(ValueError, match="replaced by cfg.expt.readout"):
        QsimProgram(SOCCFG, with_expt(cfg, **dict(BASE, parity_readout=True)))


# ---- hook contract -----------------------------------------------------------------------------------------------
class Recorder(QsimProgram):
    calls: list = []

    def initialize(self):
        Recorder.calls.append("initialize")
        super().initialize()
        self.add_pulse(ch=2, name="core_probe", style="const", freq=4000.0, phase=0, gain=self.g(100, 2), length=0.1)

    def core_pulses(self):
        Recorder.calls.append("core_pulses")
        self.pulse(ch=2, name="core_probe", t=0)
        self.delay_auto()


def test_hook_contract(cfg):
    Recorder.calls = []
    x = make(cfg, program=Recorder, init_stor=1, ro_stor=1)
    x.acquire()
    assert Recorder.calls == ["initialize", "core_pulses"] * 2      # one program per sweep point
    names = [n for n, _ in played(x.prog)]
    k = names.index("core_probe")
    assert names.index(with_prefix(x.prog, "pre_")[-1]) < k < names.index(with_prefix(x.prog, "post_")[0])
    assert len(x.prog.m1s_kwargs) == 7 and x.prog.m1s_kwargs[0]["freq"] == pytest.approx(x.prog.m1s_freq_MHz[0])


def test_v1_program_refused(cfg):
    from experiments.qsim.qsim_base import QsimProgram as V1Program
    x = make(cfg, program=V1Program)
    with pytest.raises(TypeError, match="tProc v1 program"):
        x.acquire()


# ---- QsimRProgram: hardware loop "expts" -------------------------------------------------------------------------
class GainSweep(QsimRProgram):
    def initialize(self):
        super().initialize()
        e = self.cfg.expt
        self.add_pulse(ch=2, name="swept", style="const", freq=4000.0, phase=0, length=0.1,
                       gain=self.gsweep("expts", e.start, e.start + e.step * (e.expts - 1), 2))

    def core_pulses(self):
        self.pulse(ch=2, name="swept", t=0)
        self.delay_auto()


def test_qsim_rprogram(cfg):
    c = with_expt(cfg, **dict(BASE, start=0, step=500, expts=5, readout="multiparity"))
    p = GainSweep(SOCCFG, c)
    avgi, avgq = p.acquire_iq(MockQickSocV2(SOCCFG))
    assert avgi[0].shape == (2, 5)
    assert np.allclose(p.xpts(), 500 * np.arange(5))
    assert np.allclose(p.get_pulse_param("swept", "gain", as_array=True), 500 * np.arange(5) / FULL, atol=1e-4)
    i, q = p.collect_shots_v1()
    assert i.shape == (5 * REPS * 2,)
    with pytest.raises(ValueError, match="no displacement"):
        GainSweep(SOCCFG, with_expt(cfg, **dict(BASE, start=0, step=1, expts=2, readout="wigner")))


# ---- Floquet chevron (the subclass port) -------------------------------------------------------------------------
@pytest.fixture(scope="module")
def flat_top_cfg(cfg, tmp_path_factory):
    """The pinned config with every Floquet row switched to the legacy flat_top waveform."""
    from experiments.dataset import FloquetStorageSwapDataset
    src = cfg.device.storage._ds_floquet
    d = tmp_path_factory.mktemp("floquet")
    name = "floquet_flat_top.csv"
    df = src.df.copy()
    df["waveform"] = "flat_top"
    df.to_csv(d / name, index=False)
    c = with_expt(cfg)
    c.device.storage._ds_floquet = FloquetStorageSwapDataset(name, d)
    c._multiphoton = cfg._multiphoton
    return c


def test_floquet_chevron(flat_top_cfg):
    from mmlab.experiments.qsim.floquet_chevron import FloquetChevronExperiment
    from experiments.qsim.floquet_chevron import FloquetChevronExperiment as V1
    x = make(flat_top_cfg, cls=FloquetChevronExperiment, init_stor=2, ro_stor=2, swept_params=["detune", "length"],
             detunes=[-0.5, 0.5], lengths=[0.05, 0.1, 0.2])
    d = x.acquire()
    assert d["avgi"].shape == (2, 3) and len(d["idata"]) == 6
    p, ds = x.prog, flat_top_cfg.device.storage._ds_floquet
    row = p.floquet_row_names[1]
    names = [n for n, _ in played(p)]
    assert names.count("floquet_chevron") == ds.get_pi_frac(row)
    assert p.pulses["floquet_chevron"].gen_chs == [p.m1s_ch[1]] == [1]
    assert p.get_pulse_param("floquet_chevron", "freq") == pytest.approx(ds.get_freq(row) + 0.5, abs=1e-3)
    assert p.get_pulse_param("floquet_chevron", "length") == pytest.approx(0.2, abs=3e-3)
    assert p.get_pulse_param("floquet_chevron", "gain") == pytest.approx(ds.get_gain(row) / FULL, abs=1e-4)
    k = [i for i, n in enumerate(names) if n == "floquet_chevron"]
    assert names.index(with_prefix(p, "pre_")[-1]) < k[0] and k[-1] < names.index(with_prefix(p, "post_")[0])
    assert FloquetChevronExperiment.analyze is V1.analyze


def test_floquet_chevron_refuses_arb_rows(cfg):
    """v1 behaviour (tests/test_qsim_notebook_mock_acquisition.py): preload_flattop rows take no plateau length."""
    from mmlab.experiments.qsim.floquet_chevron import FloquetChevronExperiment
    x = make(cfg, cls=FloquetChevronExperiment, init_stor=1, ro_stor=1, detune=0, swept_params=["length"],
             lengths=[0.1])
    with pytest.raises(ValueError, match="only to flat_top rows"):
        x.acquire()
