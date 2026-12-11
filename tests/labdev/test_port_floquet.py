"""Port of the Floquet train (mmlab/experiments/qsim/floquet_train.py) and its timeline check (mmlab/floquet_timing.py).

The expected per-pulse values come from v1's own code: v1 FloquetProgram's methods (experiments/qsim/floquet_train.py)
run on a recording stand-in for the v1 tProc program (V1Recorder: the pulse arguments and register instructions they
emit are recorded, the v1 arithmetic is untouched), and the recorded v1 instructions of the hardware loop are executed
(v1_set_phases). The v2 side is the compiled program run through mmlab.floquet_timing.simulate, which gives the
waveform word every pulse was sent with. (A v1 program cannot be compiled here: qick 0.2.450's v1 assembler does not
accept the v1 firmware description, KeyError 'has_weights'.)
"""
from __future__ import annotations

import warnings
from copy import deepcopy

import numpy as np
import pytest

from experiments.dataset import FloquetStorageSwapDataset
from experiments.qsim import floquet_train as v1_module
from experiments.qsim.floquet_phase_frame import advance_floquet_offsets, detuning_phase_deg
from mmlab import config
from mmlab import floquet_timing as FT
from mmlab.experiments.qsim.floquet_train import FloquetProgram
from mmlab.experiments.qsim.qsim_base import QsimExperiment
from mmlab.mock import MockQickSocV2
from tests.labdev.test_mmlab_core import SOCCFG, with_expt

V1 = v1_module.FloquetProgram
FULL = 32766
BASE = dict(init_stor=0, ro_stor=0, prepulse=False, postpulse=False, init_fock=True, parity_fast=False,
            active_reset=False, check_tproc_timing=False)
# a shot as the MBR / population jobs run it: active reset with the g herald, an encoder in front of the train
REALISTIC = dict(BASE, active_reset=True, pre_selection_reset=True, ef_reset=True, man_reset=False,
                 storage_reset=False, prepulse=True, init_fock=True, init_stor=1, check_tproc_timing=True)


@pytest.fixture(scope="module")
def cfg():
    return config.pinned()


@pytest.fixture(scope="module")
def flat_top_cfg(cfg, tmp_path_factory):
    """The pinned config with every Floquet row switched to the legacy flat_top waveform (as test_port_qsim)."""
    d = tmp_path_factory.mktemp("floquet")
    df = cfg.device.storage._ds_floquet.df.copy()
    df["waveform"] = "flat_top"
    df.to_csv(d / "floquet_flat_top.csv", index=False)
    c = with_expt(cfg)
    c.device.storage._ds_floquet = FloquetStorageSwapDataset("floquet_flat_top.csv", d)
    c._multiphoton = cfg._multiphoton
    return c


@pytest.fixture(autouse=True)
def no_v1_firmware_check(monkeypatch):
    """v1's per-train timing warning reads the v1 firmware source, which is not installed here."""
    monkeypatch.setattr(v1_module, "warn_if_tproc_falls_behind_floquet_train", lambda *a, **k: None)


# ---- programs under test ---------------------------------------------------------------------------------------
class Scramble(FloquetProgram):
    """core_pulses: one scramble of cfg.expt.swap_stors, ledger from cfg.expt.ledger0 (default zeros)."""
    def core_pulses(self):
        e = self.cfg.expt
        n = len(e.swap_stors)
        self.ledger = list(e.get("ledger0", [0.0] * n))
        self.disorder = [0.0] * n
        self._play_scramble_with_phase_offsets(self.ledger, list(e.swap_stors), self.disorder)


class FracTrain(FloquetProgram):
    def core_pulses(self):
        e = self.cfg.expt
        self.ledger = list(e.get("ledger0", [0.0] * len(e.swap_stors)))
        self._play_m1s_frac_train(e.frac_stor, e.n_frac, self.ledger, list(e.swap_stors),
                                  disorder_phase_offsets=e.get("disorder0"), logical_phase_deg=e.logical,
                                  logical_phase_step_deg=e.logical_step, inverse=e.inverse)


class CyclePairs(FloquetProgram):
    def core_pulses(self):
        e = self.cfg.expt
        self.ledger = [0.0] * len(e.swap_stors)
        self._play_closed_floquet_cycle_pairs(e.n_pairs, self.ledger, list(e.swap_stors), extra_forward=e.extra)


def build(cls, c, **expt):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return cls(SOCCFG, with_expt(c, **dict(BASE, **expt)))


def floquet_pulses(prog):
    """The pulses sent with a run-time phase (the Floquet pulses), first shot, in order."""
    return [o for o in FT.played_pulses(prog) if o.source == "r_wave"]


# ---- v1 on a recording stand-in ----------------------------------------------------------------------------------
class FullSpeedGenManager:
    """Named as v1's check wants it (_gen_mgrs[ch].__class__.__name__)."""


class V1Recorder:
    """Enough of a v1 tProc program for v1 FloquetProgram's Floquet methods. Pulse arguments (setup_and_pulse) and
    register instructions (safe_regwi, mathi, math, set via pulse, loopnz, label) are recorded; the phase arithmetic is
    v1's. Frequencies stay in MHz (freq2reg is the identity), so v1's register addition is a MHz addition here."""

    for _n in ("_mod360", "_advance_phase_offsets", "_play_closed_floquet_cycle_pairs",
               "_play_scramble_with_phase_offsets", "_scramble_detunings", "_detuned_floquet_pulse_args",
               "_play_floquet_software_loop", "_floquet_cycle_phases", "_write_floquet_phase_registers",
               "_play_floquet_hardware_loop", "_play_m1s_frac_train", "_accumulate_scramble_phases"):
        locals()[_n] = getattr(V1, _n)
    _check_scramble_ledgers = staticmethod(V1._check_scramble_ledgers)
    PHASE_SREG = 30

    def __init__(self, prog, cycle_us):
        self.cfg = deepcopy(prog.cfg)
        self.swap_ds = prog.swap_ds
        self.floquet_row_names = prog.floquet_row_names
        self.m1s_kwargs = deepcopy(prog.m1s_kwargs)
        self.m1s_waveform_mode = ["flat_top"] * 7      # the setup_and_pulse path (same phases as the register bank)
        self.prog_list, self.pulse_args = [], []
        self._cycle_us = cycle_us
        self._gen_regmap = {(1, "phase"): (1, self.PHASE_SREG)}
        self._ro_regmap = {}
        self._gen_mgrs = {ch: FullSpeedGenManager() for ch in range(8)}
        self.tproccfg = {"f_time": 430.08}

    def calculate_floquet_cycle_us(self, swap_stors=None):
        return self._cycle_us

    def deg2reg(self, deg, gen_ch=0):
        return SOCCFG.deg2reg(deg, gen_ch=gen_ch)

    def freq2reg(self, f, gen_ch=0):
        return f

    def ch_page(self, ch):
        return 1

    def sreg(self, ch, name):
        return self.PHASE_SREG

    def setup_and_pulse(self, **kw):
        self.pulse_args.append(dict(kw))
        self.prog_list.append(("set_imm", kw["phase"]))

    def set_pulse_registers(self, **kw):
        pass

    def sync_all(self, *a, **k):
        pass

    def safe_regwi(self, page, reg, value, *a):
        self.prog_list.append(("regwi", page, reg, value))

    def mathi(self, page, rd, rs, op, imm):
        self.prog_list.append(("mathi", page, rd, rs, op, imm))

    def math(self, page, rd, rs1, op, rs2):
        self.prog_list.append(("math", page, rd, rs1, op, rs2))

    def pulse(self, ch, t="auto"):
        self.prog_list.append(("set", 1, self.PHASE_SREG))

    def label(self, name):
        self.prog_list.append(("label", name))

    def loopnz(self, page, reg, name):
        self.prog_list.append(("loopnz", page, reg, name))


def v1_set_phases(rec: V1Recorder) -> list[int]:
    """Execute the recorded v1 instructions as the v1 tProc does (32-bit registers, loopnz) -> the phase register of
    every pulse."""
    M = 0xFFFFFFFF
    labels = {ins[1]: k for k, ins in enumerate(rec.prog_list) if ins[0] == "label"}
    regs, out, k = {}, [], 0
    while k < len(rec.prog_list):
        ins = rec.prog_list[k]
        k += 1
        if ins[0] == "set_imm":
            out.append(ins[1] & M)
        elif ins[0] == "regwi":
            regs[ins[1:3]] = ins[3] & M
        elif ins[0] == "mathi":
            _, p, rd, rs, op, imm = ins
            regs[(p, rd)] = (regs[(p, rs)] + imm if op == "+" else regs[(p, rs)] - imm) & M
        elif ins[0] == "math":
            _, p, rd, rs1, op, rs2 = ins
            regs[(p, rd)] = (regs[(p, rs1)] + regs[(p, rs2)] if op == "+" else regs[(p, rs1)] - regs[(p, rs2)]) & M
        elif ins[0] == "set":
            out.append(regs[(ins[1], ins[2])])
        elif ins[0] == "loopnz":
            _, p, r, name = ins
            if regs[(p, r)] != 0:
                regs[(p, r)] -= 1
                k = labels[name]
    return out


def v1_scramble(prog, ledger0=None, hardware=None):
    """v1's _play_scramble_with_phase_offsets with prog's config -> (phases, ledger after, disorder after, recorder)."""
    rec = V1Recorder(prog, prog.floquet_cycle_us)
    if hardware is not None:
        rec.cfg.expt.floquet_hardware_loop = hardware
    n = len(prog.cfg.expt.swap_stors)
    ledger = list(ledger0 if ledger0 is not None else [0.0] * n)
    disorder = [0.0] * n
    rec._play_scramble_with_phase_offsets(ledger, list(prog.cfg.expt.swap_stors), disorder)
    return v1_set_phases(rec), ledger, disorder, rec


# ---- the scramble: phases, frequencies, gains, lengths, times ----------------------------------------------------
@pytest.mark.parametrize("stors, cycles, palindrome, detunings", [
    ([1, 2, 3, 4], 6, False, None),
    ([4, 7], 9, True, None),
    ([2, 5, 6], 4, False, [0.3, -1.25, 0.0]),
])
def test_software_loop_matches_v1(cfg, stors, cycles, palindrome, detunings):
    p = build(Scramble, cfg, swap_stors=stors, floquet_cycle=cycles, scramble_sync_cycles=2,
              palindrome_scramble=palindrome, detunings=detunings, ledger0=[11.0 * k for k in range(len(stors))])
    pulses = floquet_pulses(p)
    v1_phases, v1_ledger, v1_disorder, rec = v1_scramble(p, ledger0=[11.0 * k for k in range(len(stors))])
    assert len(pulses) == len(v1_phases) == cycles * len(stors)
    assert [o.wave["phase"] for o in pulses] == v1_phases            # every pulse of every cycle, register exact
    assert p.ledger == v1_ledger and p.disorder == pytest.approx(v1_disorder)
    # frequency (v1: freq + detuning), gain (DAC units), envelope length, line: per pulse, from v1's pulse arguments
    for o, a in zip(pulses, rec.pulse_args):
        assert o.gen == a["ch"] == 1
        assert o.wave["freq"] == SOCCFG.freq2reg(a["freq"], gen_ch=1)
        assert o.wave["gain"] == a["gain"]                           # gain_v2 * maxv = DAC units, exact
        assert o.wave["length"] == 21                                # preload_flattop: 6 x 1 ramp + 15 plateau cycles
    # one slot per pulse: the pulse plus the sync, as v1's pulse + sync_all(scramble_sync_cycles)
    slots = np.diff([o.scheduled for o in pulses])
    assert set(slots) == {21 + 2}
    assert p.floquet_cycle_us == pytest.approx(SOCCFG.cycles2us(23 * len(stors)))
    if detunings:
        exp = [(360.0 * d * cycles * p.floquet_cycle_us) % 360 for d in detunings]
        assert p.disorder == pytest.approx(exp)


@pytest.mark.parametrize("stors", [[1, 2, 3, 4], [4, 7], [1, 2, 3, 4, 5, 6, 7]])
def test_hardware_loop_matches_v1_registers(cfg, stors):
    """v1: phase register = deg2reg(first) + k * deg2reg(step), 32-bit wrap. 7 modes leave too few data registers
    for the step registers, so the step goes through the scratch register: same values."""
    cycles = 40
    p = build(Scramble, cfg, swap_stors=stors, floquet_cycle=cycles, scramble_sync_cycles=1, floquet_hardware_loop=True,
              detunings=[0.1 * k for k in range(len(stors))])
    pulses = floquet_pulses(p)
    v1_phases, v1_ledger, _, rec = v1_scramble(p)
    assert len(pulses) == len(v1_phases) == cycles * len(stors)
    assert [o.wave["phase"] for o in pulses] == v1_phases
    assert p.ledger == v1_ledger
    assert ("loopnz" in [ins[0] for ins in rec.prog_list])            # v1 really took its hardware-loop path
    # the accumulation wraps: some mode's register passes 2**32 during the train
    raw = np.array([o.wave["phase"] for o in pulses]).reshape(cycles, len(stors))
    assert np.any(np.diff(raw.astype(np.int64), axis=0) < 0)
    k = -(-FloquetProgram.PULSES_PER_ITERATION // len(stors))         # cycles per loop iteration
    assert p.asm().count("WPORT_WR p1 r_wave") == len(stors) * (k + cycles % k)
    assert len(p.binprog["pmem"]) < 200


def test_hardware_and_software_loops_agree_within_rounding(cfg):
    """v1's two paths differ only by the rounding the hardware loop accumulates (a few LSB of 2**32)."""
    kw = dict(swap_stors=[1, 2, 3, 4], floquet_cycle=50, scramble_sync_cycles=1)
    sw = [o.wave["phase"] for o in floquet_pulses(build(Scramble, cfg, **kw))]
    hw = [o.wave["phase"] for o in floquet_pulses(build(Scramble, cfg, floquet_hardware_loop=True, **kw))]
    d = (np.array(hw, dtype=np.int64) - np.array(sw, dtype=np.int64) + 2 ** 31) % 2 ** 32 - 2 ** 31
    assert np.max(np.abs(d)) < 200 and np.any(d != 0)


def test_update_phases_false_and_zero_cycles(cfg):
    p = build(Scramble, cfg, swap_stors=[1, 2], floquet_cycle=3, update_phases=False, ledger0=[90.0, 45.0])
    assert [o.wave["phase"] for o in floquet_pulses(p)] == [SOCCFG.deg2reg(x, gen_ch=1) for x in (90, 45) * 3]
    assert p.ledger == [90.0, 45.0]
    for hw in (False, True):
        p0 = build(Scramble, cfg, swap_stors=[1, 2], floquet_cycle=0, floquet_hardware_loop=hw)
        assert floquet_pulses(p0) == [] and p0.ledger == [0.0, 0.0]


def test_refusals_as_v1(cfg):
    with pytest.raises(ValueError, match="palindrome"):
        build(Scramble, cfg, swap_stors=[1, 2], floquet_cycle=2, floquet_hardware_loop=True, palindrome_scramble=True)
    with pytest.raises(ValueError, match="non-negative"):
        build(Scramble, cfg, swap_stors=[1, 2], floquet_cycle=-1)
    with pytest.raises(AssertionError, match="detunings"):
        build(Scramble, cfg, swap_stors=[1, 2], floquet_cycle=1, detunings=[0.1])


# ---- fractional trains and closed cycle pairs -------------------------------------------------------------------
@pytest.mark.parametrize("hardware", [False, True])
@pytest.mark.parametrize("inverse, logical, step", [(False, 30.0, 180.0), (True, 0.0, 0.0), (False, 359.0, 97.3)])
def test_frac_train_matches_v1(cfg, hardware, inverse, logical, step):
    expt = dict(swap_stors=[2, 5], frac_stor=5, n_frac=12, logical=logical, logical_step=step, inverse=inverse,
                floquet_hardware_loop=hardware, ledger0=[3.0, 250.0], disorder0=[0.0, 17.5], scramble_sync_cycles=2)
    p = build(FracTrain, cfg, **expt)
    rec = V1Recorder(p, 0.0)
    ledger = [3.0, 250.0]
    rec._play_m1s_frac_train(5, 12, ledger, [2, 5], disorder_phase_offsets=[0.0, 17.5], logical_phase_deg=logical,
                             logical_phase_step_deg=step, inverse=inverse)
    pulses = floquet_pulses(p)
    assert [o.wave["phase"] for o in pulses] == v1_set_phases(rec)
    assert p.ledger == ledger
    assert all(o.wave["freq"] == SOCCFG.freq2reg(p.m1s_freq_MHz[4], gen_ch=1) for o in pulses)


@pytest.mark.parametrize("extra", [False, True])
def test_closed_cycle_pairs_match_v1(cfg, extra):
    p = build(CyclePairs, cfg, swap_stors=[1, 3, 6], n_pairs=3, extra=extra, zero_floquet_gain=False)
    rec = V1Recorder(p, 0.0)
    ledger = [0.0, 0.0, 0.0]
    rec._play_closed_floquet_cycle_pairs(3, ledger, [1, 3, 6], extra_forward=extra)
    pulses = floquet_pulses(p)
    assert [o.wave["phase"] for o in pulses] == v1_set_phases(rec)
    assert len(pulses) == 3 * 6 + (3 if extra else 0) and p.ledger == ledger
    # the adjoint half: the forward phases reversed, + 180 degrees
    ph = [o.wave["phase"] for o in pulses[:6]]
    assert ph[3:] == [(x + 2 ** 31) % 2 ** 32 for x in reversed(ph[:3])]
    z = build(CyclePairs, cfg, swap_stors=[1, 3], n_pairs=1, extra=False, zero_floquet_gain=True)
    assert [o.wave["gain"] for o in floquet_pulses(z)] == [0] * 4


# ---- flat_top rows: three waveforms per pulse, each with the phase --------------------------------------------------
@pytest.mark.parametrize("hardware", [False, True])
def test_flat_top_rows(flat_top_cfg, hardware):
    p = build(Scramble, flat_top_cfg, swap_stors=[1, 2], floquet_cycle=5, scramble_sync_cycles=1,
              floquet_hardware_loop=hardware)
    pulses = floquet_pulses(p)
    v1_phases, v1_ledger, _, _ = v1_scramble(p)
    assert len(pulses) == 3 * len(v1_phases)
    for k, ph in enumerate(v1_phases):
        up, flat, down = pulses[3 * k: 3 * k + 3]
        assert up.wave["phase"] == flat.wave["phase"] == down.wave["phase"] == ph
        assert up.scheduled == flat.scheduled == down.scheduled         # segments concatenate in the generator
        ramp = SOCCFG.us2cycles(flat_top_cfg.device.manipulate.ramp_sigma, gen_ch=1) * 6 // 2
        assert up.wave["length"] == down.wave["length"] == ramp
        assert flat.wave["length"] == SOCCFG.us2cycles(p.m1s_length[[0, 1][k % 2]], gen_ch=1)
    assert p.ledger == v1_ledger
    total = 2 * ramp + SOCCFG.us2cycles(p.m1s_length[0], gen_ch=1)
    assert p.calculate_floquet_cycle_us([1]) == pytest.approx(SOCCFG.cycles2us(total + 1))


def test_gauss_rows(cfg, tmp_path):
    df = cfg.device.storage._ds_floquet.df.copy()
    df["waveform"] = "gauss"
    df.to_csv(tmp_path / "g.csv", index=False)
    c = with_expt(cfg)
    c.device.storage._ds_floquet = FloquetStorageSwapDataset("g.csv", tmp_path)
    c._multiphoton = cfg._multiphoton
    p = build(Scramble, c, swap_stors=[1, 2], floquet_cycle=3, scramble_sync_cycles=1)
    pulses = floquet_pulses(p)
    assert [o.wave["phase"] for o in pulses] == v1_scramble(p)[0]
    assert {o.wave["length"] for o in pulses} == {SOCCFG.us2cycles(0.02 * 4, gen_ch=1)}


# ---- limits ------------------------------------------------------------------------------------------------------
def test_software_loop_program_memory_limit(cfg):
    """3 instructions per arb pulse: about 5000 pulses fill the 16384-word program memory (v1 had 32768)."""
    ok = build(Scramble, cfg, swap_stors=[1, 2], floquet_cycle=2000, update_phases=False)
    assert 4 * 2000 * 3 // 4 < len(ok.binprog["pmem"]) < 16384
    with pytest.raises(RuntimeError, match="words of pmem"):
        build(Scramble, cfg, swap_stors=[1, 2], floquet_cycle=2800, update_phases=False)


def test_hardware_loop_limits(cfg):
    p = build(Scramble, cfg, swap_stors=[1, 2, 3, 4], floquet_cycle=10 ** 6, floquet_hardware_loop=True)
    assert len(p.binprog["pmem"]) < 200 and p.ledger == pytest.approx(
        [(10 ** 6 * s) % 360 for s in p._floquet_cycle_phases([0.0] * 4, [1, 2, 3, 4], True)[1]], abs=1e-6)
    r = FT.check_timeline(p, ranges=p._floquet_trains)                  # fast-forwards the loop
    assert r.executed_instructions < 10 ** 5
    with pytest.raises(ValueError, match="2\\*\\*23"):
        build(Scramble, cfg, swap_stors=[1], floquet_cycle=2 ** 23 + 1, floquet_hardware_loop=True)


def test_registers_and_wmem(cfg):
    """One wmem entry per (detuned) mode pulse; the hardware loop holds a phase and a step register per mode while
    they fit, else the scratch register carries the step."""
    p4 = build(Scramble, cfg, swap_stors=[1, 2, 3, 4], floquet_cycle=3, floquet_hardware_loop=True)
    assert {f"floquet_phase{k}" for k in range(4)} | {f"floquet_step{k}" for k in range(4)} <= set(p4.reg_dict)
    p7 = build(Scramble, cfg, swap_stors=list(range(1, 8)), floquet_cycle=3, floquet_hardware_loop=True)
    assert not any(k.startswith("floquet_step") for k in p7.reg_dict) and "scratch" in p7.reg_dict
    assert len([k for k in p7.pulses if k.startswith("floquet")]) == 7


# ---- the timeline check ------------------------------------------------------------------------------------------
def test_timeline_model_counts_instructions(cfg):
    """Cost model: 4 ticks per instruction. Software loop: 3 instructions per pulse; a pinned pulse slot is 23 ticks
    with sync 2, so the tProc gains 11 ticks per pulse once the train runs."""
    p = build(Scramble, cfg, swap_stors=[1, 2], floquet_cycle=30, scramble_sync_cycles=2)
    leads = [o.lead for o in FT.check_timeline(p, ranges=p._floquet_trains, outer_iterations=1).outputs]
    assert np.allclose(np.diff(leads)[5:], 23 - 3 * 4)


def test_realistic_shots_keep_ahead(cfg):
    """The settings in use, on the pinned config, with active reset, a herald and an encoder before the train:
    MBR jobs (software loop, sync 2, 4 modes, 198 cycles), FLOQUET_DEFAULTS (hardware loop, sync 1) with 4 modes."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        mbr = Scramble(SOCCFG, with_expt(cfg, **dict(REALISTIC, swap_stors=[1, 2, 3, 4], floquet_cycle=198,
                                                     scramble_sync_cycles=2)))
        hw4 = Scramble(SOCCFG, with_expt(cfg, **dict(REALISTIC, swap_stors=[1, 2, 3, 4], floquet_cycle=400,
                                                     scramble_sync_cycles=1, floquet_hardware_loop=True)))
    assert mbr.timeline.feasible and hw4.timeline.feasible
    assert mbr.timeline.min_lead_us > 1.0                    # the lead built up by the herald wait and the encoder


@pytest.fixture(scope="module")
def short_pulse_cfg(cfg, tmp_path_factory):
    """Every Floquet plateau cut to 7.5 ns (as v1's tests/test_floquet_instruction_timing.py): 9-cycle pulses."""
    d = tmp_path_factory.mktemp("floquet_short")
    df = cfg.device.storage._ds_floquet.df.copy()
    df["len (mus)"] = 0.0075
    df.to_csv(d / "short.csv", index=False)
    c = with_expt(cfg)
    c.device.storage._ds_floquet = FloquetStorageSwapDataset("short.csv", d)
    c._multiphoton = cfg._multiphoton
    return c


@pytest.mark.parametrize("hardware", [False, True])
def test_timeline_check_warns_when_the_tproc_falls_behind(short_pulse_cfg, hardware):
    """9-cycle pulses with sync 1: a 10-tick slot, 3 (software) or 4 (hardware) instructions = 12 or 16 ticks per
    pulse in the model; the lead from the herald and the encoder runs out within a few hundred pulses."""
    c = with_expt(short_pulse_cfg, **dict(REALISTIC, swap_stors=[4, 7], floquet_cycle=600, scramble_sync_cycles=1,
                                          floquet_hardware_loop=hardware))
    with pytest.warns(UserWarning, match="Floquet trains: the tProc issues"):
        p = Scramble(SOCCFG, c)
    assert not p.timeline.feasible
    if hardware:          # at one instruction per core clock (the nominal pipeline) the hardware loop keeps ahead
        assert FT.check_timeline(p, ranges=p._floquet_trains, costs=dict(instruction=1.0, taken_jump_extra=2.0)).feasible


def test_timeline_check_follows_data_registers_and_waits(cfg):
    """The model on a whole shot: every readout trigger is counted, the readout WAITs reset the lead."""
    p = build(Scramble, cfg, **dict(REALISTIC, swap_stors=[1, 2], floquet_cycle=2))
    m = FT.simulate(p, outer_iterations=1)
    assert sum(o.kind == "trig" for o in m.outputs) == 2 * p.ro_chs[p.adc_ch]["trigs"]     # set and clear
    assert len([o for o in m.outputs if o.source == "r_wave"]) == 4


# ---- acquisition -------------------------------------------------------------------------------------------------
class FloquetCycleExperiment(QsimExperiment):
    default_program = Scramble


def test_mock_acquire_sweeping_cycles(cfg):
    x = FloquetCycleExperiment.__new__(FloquetCycleExperiment)
    x.cfg = with_expt(cfg, **dict(BASE, prepulse=True, postpulse=True, init_stor=2, ro_stor=2, swap_stors=[1, 2],
                                  swept_params=["floquet_cycle"], floquet_cycles=[0, 3, 7], readout="parity"))
    x.soccfg = SOCCFG
    x.im = {x.cfg.aliases.soc: MockQickSocV2(SOCCFG)}
    d = x.acquire()
    assert d["avgi"].shape == (3,) and list(d["xpts"]) == [0, 3, 7]
    assert len(d["idata"]) == 3 and d["idata"][0].shape == (10,)
    assert len(floquet_pulses(x.prog)) == 14


def test_v1_method_names_kept():
    from mmlab.experiments.qsim.qsim_base import QsimProgram
    names = [n for n in vars(V1) if n.startswith(("_play", "calculate", "_advance", "_floquet", "_write", "_accum",
                                                  "_scramble", "_detuned", "_check", "_mod"))]
    assert all(callable(getattr(FloquetProgram, n)) for n in names)
    assert issubclass(FloquetProgram, QsimProgram)


# ---- MBRRamseyProgram on the v2 FloquetProgram (mmlab/experiments/qsim/mbr_ramsey.py) -------------------------------
from experiments.qsim.mbr_campaign import build_campaign, fixed_n_occupations  # noqa: E402
from experiments.qsim.mbr_time_trace import MBRTimeTraceExperiment as V1TimeTrace  # noqa: E402
from experiments.qsim.notebook_helpers.defaults import (  # noqa: E402
    ACTIVE_RESET_DEFAULTS, FLOQUET_DEFAULTS, MEASUREMENT_CONFIG_DEFAULTS)
from mmlab.experiments.qsim.mbr_ramsey import MBRJobExperiment, MBRRamseyProgram, encoder_pads_us  # noqa: E402

MBR_STORS = [1, 2, 3, 4]


def mbr_expt(initial, final, cycle=4, **kw):
    """As tests/test_mbr_encoder_pad.py: the campaign defaults plus one TimeTrace job's settings, at one point."""
    campaign = build_campaign(FLOQUET_DEFAULTS, ACTIVE_RESET_DEFAULTS, MEASUREMENT_CONFIG_DEFAULTS, modes=MBR_STORS,
                              reps=1)
    e = dict(campaign.defaults)
    e.update(V1TimeTrace.job_config(initial, final, [0, cycle], MBR_STORS, sync_cycles=campaign.sync_cycles, reps=1))
    for k in ("reps", "rounds", "qubits"):
        e.pop(k, None)
    e.update(floquet_cycle=cycle, spectroscopy_prep_phase=0.0, spectroscopy_analyzer_phase=90.0)
    e.update(kw)
    return e


def mbr(cfg, initial, final, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return MBRRamseyProgram(SOCCFG, with_expt(cfg, **mbr_expt(initial, final, **kw)))


@pytest.mark.parametrize("N", [1, 2])
def test_mbr_pads_equalize_the_decoder_start(cfg, N):
    occupations = [tuple(o) for o in fixed_n_occupations(N, len(MBR_STORS) + 1)]
    final = occupations[0]
    unpadded = [mbr(cfg, o, final) for o in occupations]
    assert len({p.encoder_clocks for p in unpadded}) > 1, "encoders of this sector should differ in length"
    assert len({p.decoder_start_clocks for p in unpadded}) > 1
    pads = encoder_pads_us(cfg, SOCCFG, occupations, mbr_expt(final, final))
    assert min(pads.values()) == 0.0
    padded = [mbr(cfg, o, final, encoder_pad_us=pads[o]) for o in occupations]
    assert len({p.decoder_start_clocks for p in padded}) == 1
    assert padded[0].decoder_start_clocks == max(p.decoder_start_clocks for p in unpadded)


def test_mbr_zero_pad_leaves_the_program_unchanged(cfg):
    o = tuple(fixed_n_occupations(1, 5)[1])
    a, b = mbr(cfg, o, o), mbr(cfg, o, o, encoder_pad_us=0.0)
    assert a.asm() == b.asm() and a.encoder_clocks == b.encoder_clocks
    with pytest.raises(ValueError, match="encoder_pad_us"):
        mbr(cfg, o, o, encoder_pad_us=-1.0)


def test_mbr_sequence(cfg):
    """Prep half-pi, encoder, the train (v1's phases), decoder with the disorder phase on the storage swaps, analyzer
    half-pi at analyzer - cycles x per-cycle correction."""
    initial, final = (0, 1, 0, 0, 0), (0, 0, 0, 1, 0)
    detunings = [0.0, 0.2, -0.4, 0.0]                  # S3, the decoded mode, at -0.4 MHz
    p = mbr(cfg, initial, final, cycle=6, detunings=detunings, final_analyzer_phase_per_cycle_deg=7.5,
            spectroscopy_prep_phase=180.0, check_tproc_timing=True)
    assert p.timeline.feasible
    v1_phases, v1_ledger, v1_disorder, _ = v1_scramble(p)
    assert [o.wave["phase"] for o in floquet_pulses(p)] == v1_phases
    pre = [k for k in p.pulses if k.startswith("floquet_spec_pre_")]
    post = [k for k in p.pulses if k.startswith("floquet_spec_post_")]
    assert p.get_pulse_param(pre[0], "phase") == pytest.approx(180.0)
    assert p.get_pulse_param(post[-1], "phase") == pytest.approx((90.0 - 6 * 7.5) % 360)
    # the inverse storage swap of S3 (the decoded mode): 180 + its disorder phase
    disorder = (360.0 * -0.4 * 6 * p.floquet_cycle_us) % 360
    phases = [p.get_pulse_param(k, "phase") for k in post]
    assert any(abs(ph - (180.0 + disorder) % 360) < 1e-3 for ph in phases)


class TimeTraceProgram(MBRRamseyProgram):
    """v1 MBRTimeTraceProgram on the v2 base (ramsey_phase -> preparation and analyzer phases)."""
    def initialize(self):
        e = self.cfg.expt
        e.spectroscopy_prep_phase, e.spectroscopy_analyzer_phase = (float(x) for x in e.ramsey_phase)
        super().initialize()


class TimeTrace(MBRJobExperiment):
    default_program = TimeTraceProgram


def test_mbr_job_mock_acquire(cfg):
    o = tuple(fixed_n_occupations(1, 5)[2])
    e = mbr_expt(o, o)
    e.update(floquet_cycles=[0, 2], check_tproc_timing=False)
    x = TimeTrace.__new__(TimeTrace)
    x.cfg = with_expt(cfg, **e)
    x.soccfg = SOCCFG
    ground = lambda n, reads: [np.full((n * r, 2), -10 ** 6, dtype=np.int64) for r in reads]
    x.im = {x.cfg.aliases.soc: MockQickSocV2(SOCCFG, respond=ground)}
    d = x.acquire()
    assert d["avgi"].shape == (2, 4) and list(d["ypts"]) == [0, 2]
    assert len(d["idata"]) == 8 and d["idata"][0].shape == (10 * x.cfg.read_num,)
    assert TimeTrace.from_h5file.__func__ is V1TimeTrace.from_h5file.__func__
