"""Each M1 timeline (mmlab/m1.py) against its port on the same values, pulse by pulse (mmlab.core.compile.schedule),
with the port configured as autocal's old ladder and manipulate phases configured it. Differences must be listed
deviations; they are checked here exactly, with the expected numbers worked out from the deviation. Helpers and the
pinned config: tests/labdev/test_sequencer_equivalence.py.

Stream G (12-18) deleted the ports that only the old phases ran (t2_ramsey, pulse_probe_f0g1_spectroscopy,
length_rabi_f0g1_general, error_amplification_2d, parity_delay, parity_freq, parity_gain): their schedules on the pinned
config are frozen in tests/data/m1_port_frozen.json (made with the ports at the parent of the deleting commit), and
the timelines are compared with those rows, with the same deviations. amplitude_rabi, error_amplification and t2_cavity
are still ports (other code uses them).

`uv run tools/test_labdev.py tests/labdev/test_m1_equivalence.py`
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from mmlab import legacy
from mmlab import m1 as E
from mmlab.core.device import Device
from mmlab.core.pulse import Sweep
from tests.labdev.test_sequencer_equivalence import (  # noqa: F401
    SOCCFG,
    assert_same,
    cfg,
    cyc,
    mine,
    port,
    sched,
)

DAC = 32766
FROZEN = json.loads((Path(__file__).parents[1] / "data" / "m1_port_frozen.json").read_text())["rows"]


@pytest.fixture(scope="module")
def dev(cfg):
    mm_hw = {"dacs": dict(cfg.hw.soc.dacs), "adcs": {"readout": dict(cfg.hw.soc.adcs.readout)}}
    return Device.from_values(legacy.native(cfg), mm_hw)


@pytest.fixture(scope="module")
def cal(cfg):
    return SimpleNamespace(wiring={"dacs": dict(cfg.hw.soc.dacs), "adcs": {"readout": dict(cfg.hw.soc.adcs.readout)}})


@pytest.fixture(scope="module")
def base(cfg):
    """v1's gate-table builder (what autocal's _util.pulses uses)."""
    from experiments.MM_dual_rail_base import MM_dual_rail_base
    return MM_dual_rail_base(cfg, SOCCFG)


def table(base, cfg, seq):
    return base.get_prepulse_creator(seq, cfg).pulse.tolist() if seq else []


def prep(n):
    out = []
    for i in range(n):
        out += [["multiphoton", f"g{i}-e{i}", "pi", 0], ["multiphoton", f"e{i}-f{i}", "pi", 0],
                ["multiphoton", f"f{i}-g{i + 1}", "pi", 0]]
    return out


def dac(cfg, tr, field, pulse="pi"):
    from mmlab.legacy import _ladder_parse
    key, n = _ladder_parse(tr)
    return cfg.device.multiphoton[pulse][key][field][n]


# ---- the ladder -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("tr", ["g0-e0", "e1-f1"])
def test_rung_ramsey(cfg, dev, cal, tr):
    """Port: t2_ramsey, 0.2 MHz, 75 x 0.05 us, user_defined_freq [True, f, gain // 2, sigma] (frozen)."""
    n = int(tr[1])
    g = int(dac(cfg, tr, "gain"))
    m = mine(cal, E.rung_ramsey(dev, tr, Sweep(0.01, 0.01 + 0.05 * 74, 75), detuning=0.2).timeline)
    first = 3 * n + (1 if tr[0] == "e" else 0)        # index of the first pi/2
    for k in (0, 1, 74):
        a, b = FROZEN[f"rung_ramsey/{tr}/wait={k}"], sched(m, cal, {"wait": k})
        # DEVIATIONS: the frame phase (0.02 + start + k step) and the pi/2 gain (pi / 2, not the DAC gain // 2)
        off = 360 * 0.2 * (0.03 + k * cyc(0.05)) - 360 * 0.2 * 0.05 * k
        for j in (first, first + 1):
            assert b[j]["gain"] - a[j]["gain"] == pytest.approx((g / 2 - g // 2) / DAC, abs=1e-9)
            b[j]["gain"] = a[j]["gain"]
        assert_same(a, b, phase_offset=lambda j: off if j == first + 1 else 0.0)


AMPRABI = dict(start=50, step=450, expts=72, sigma_test=None, pulse_type="gauss", checkEF=False, pulse_ge_init=False,
               pulse_ge_after=False, flat_length=0, gate_based=False, relax_delay=2500)


@pytest.mark.parametrize("tr", ["g0-e0", "g1-e1", "e1-f1"])
def test_rung_amplitude_rabi(cfg, dev, cal, base, tr):
    from mmlab.experiments.single_qubit.amplitude_rabi import AmplitudeRabiProgram
    n = int(tr[1])
    pre = prep(n) + ([["multiphoton", f"g{n}-e{n}", "pi", 0]] if tr[0] == "e" else [])
    post = [["multiphoton", f"g{n}-e{n}", "pi", 0]] if tr[0] == "e" else []
    p = port(cfg, AmplitudeRabiProgram, **dict(AMPRABI, sigma_test=dac(cfg, tr, "sigma"),
                                               user_defined_freq=[True, dac(cfg, tr, "frequency")],
                                               prepulse=bool(pre), pre_sweep_pulse=table(base, cfg, pre),
                                               postpulse=bool(post), post_sweep_pulse=table(base, cfg, post)))
    m = mine(cal, E.rung_amplitude_rabi(dev, tr, Sweep(50 / DAC, (50 + 450 * 71) / DAC, 72)).timeline)
    for k in (0, 40, 71):
        assert_same(sched(p, cal, {"gain": k}), sched(m, cal, {"gain": k}))


@pytest.mark.parametrize("tr,kind,par", [("g1-e1", "pi", "gain"), ("e0-f0", "pi", "frequency"),
                                         ("g0-e0", "hpi", "gain"), ("f0-g1", "pi", "frequency"),
                                         ("f1-g2", "pi", "frequency")])
def test_error_amplification(cfg, dev, cal, tr, kind, par):
    from mmlab.experiments.single_qubit.error_amplification import (
        ErrorAmplificationProgram,
    )
    if par == "gain":
        c = int(dac(cfg, tr, "gain", kind))
        start, step, x = c - 500, 40, Sweep((c - 500) / DAC, (c - 500 + 40 * 24) / DAC, 25)
    else:
        f = dac(cfg, tr, "frequency", kind)
        start, step, x = f - 0.2, 0.4 / 50, Sweep(f - 0.2, f - 0.2 + 0.4 / 50 * 49, 50)
    for n in (1, 3):
        p = port(cfg, ErrorAmplificationProgram, pulse_type=["multiphoton", tr, kind, 0], parameter_to_test=par,
                 start=start, step=step, expts=x.n, n_pulses=n, active_reset=False, relax_delay=2500)
        scan = E.error_amplification(dev, tr, x, kind=kind, parameter=par, n_max=n, n_start=n)
        m = mine(cal, scan.outer.build(n))
        for k in (0, x.n - 1):
            assert_same(sched(p, cal, {"x": k}), sched(m, cal, {"x": k}))
    assert scan.meta["final"] == ("e" if tr[0] == "f" else "g")


@pytest.mark.parametrize("n", [0, 1])
def test_sideband_spectroscopy(dev, cal, n):
    """Port: pulse_probe_f0g1_spectroscopy, 1965 .. 2010 MHz in 1500 points, 1000 DAC, 20 us, after |n>, g-e, e-f
    (frozen)."""
    step = (2010 - 1965) / 1499
    m = mine(cal, E.sideband_spectroscopy(dev, n, Sweep(1965, 1965 + step * 1499, 1500)).timeline)
    for k in (0, 777, 1499):
        assert_same(FROZEN[f"sideband_spectroscopy/n={n}/freq={k}"], sched(m, cal, {"freq": k}))


def _gen_cycle(cal):
    ch = cal.wiring["dacs"]["sideband"]["ch"][0]
    return 1 / SOCCFG["gens"][ch]["f_fabric"]


@pytest.mark.parametrize("n", [0, 1])
def test_sideband_length_rabi_and_chevron(cfg, dev, cal, n):
    """One port program (length_rabi_f0g1_general, frozen) per length (and per frequency for the chevron) against the
    hardware sweeps. The lengths are whole sideband-generator cycles, so the snapped hardware step is the port's
    length."""
    tr = f"f{n}-g{n + 1}"
    f0 = dac(cfg, tr, "frequency")
    c = _gen_cycle(cal)
    L = Sweep(3 * c, 3 * c + 18 * c * 49, 50)
    m1 = mine(cal, E.sideband_length_rabi(dev, n, L).timeline)
    F = Sweep(f0 - 5, f0, 11)
    m2 = mine(cal, E.sideband_chevron(dev, n, F, L).timeline)
    for k in (0, 49):
        assert_same(FROZEN[f"sideband_length_rabi/n={n}/length={k}"], sched(m1, cal, {"length": k}))
        for j in (0, 10):
            # qick rounds the swept frequency's step: point j is within 2 kHz... here 1.5 Hz of nominal
            assert_same(FROZEN[f"sideband_chevron/n={n}/freq={j}/length={k}"], sched(m2, cal, {"freq": j, "length": k}),
                        tol=5e-6)


def test_n1_map(cfg, dev, cal):
    """Port: error_amplification_2d, N = 1, override_length per row (frozen)."""
    tr = "f0-g1"
    f0, L0 = dac(cfg, tr, "frequency"), dac(cfg, tr, "length")
    c = _gen_cycle(cal)
    lo = round(0.85 * L0 / c) * c
    L = Sweep(lo, lo + 4 * 12 * c, 5)
    F = Sweep(f0 - 0.6, f0 + 0.6, 49)
    m = mine(cal, E.n1_map(dev, 0, F, L).timeline)
    for i in (0, 4):
        for k in (0, 24, 48):
            assert_same(FROZEN[f"n1_map/length={i}/freq={k}"], sched(m, cal, {"freq": k, "length": i}))


# ---- M1 itself --------------------------------------------------------------------------------------------------------
def test_parity_delay(dev, cal):
    """Port: parity_delay with |1>, length_placeholder = the played wait of point 120 (frozen)."""
    m = mine(cal, E.parity_delay(dev, Sweep(0.01, 0.01 + 0.02 * 199, 200)).timeline)
    w = 0.01 + 0.02 * 120 + 120 * (cyc(0.02) - 0.02)     # the played (snapped) wait of point 120
    a, b = FROZEN["parity_delay/wait=120"], sched(m, cal, {"wait": 120})
    hp = [k for k, r in enumerate(a) if r["kind"] == "pulse" and r["line"] == "qubit"][-2:]
    # DEVIATIONS: first pi/2 10 ns earlier (one table gap less), the wait between the pulses is the swept value
    # (port + 30 ns), the readout 10 ns closer to the second pi/2
    assert b[hp[0]]["t"] - a[hp[0]]["t"] == pytest.approx(-cyc(0.01), abs=1e-6)
    sep_a = a[hp[1]]["t"] - a[hp[0]]["t"] - a[hp[0]]["length"]
    sep_b = b[hp[1]]["t"] - b[hp[0]]["t"] - b[hp[0]]["length"]
    assert sep_a == pytest.approx(cyc(w) + 3 * cyc(0.01), abs=1e-6) and sep_b == pytest.approx(cyc(w), abs=1e-6)
    for k, r in enumerate(b):
        r["t"] -= -cyc(0.01) if k == hp[0] else -4 * cyc(0.01) if k == hp[1] else -5 * cyc(0.01) if k > hp[1] else 0
    assert_same(a, b)


def test_parity_frequency(dev, cal):
    """Port: parity_freq, one program per frequency, displace (True, 0.1, 1000) (frozen)."""
    f0 = dev.M1.freq
    F = Sweep(f0 - 30, f0 + 30, 101)
    m = mine(cal, E.parity_frequency(dev, F).timeline)
    for k in (0, 50, 100):
        a, b = FROZEN[f"parity_frequency/freq={k}"], sched(m, cal, {"freq": k})
        # DEVIATIONS: the parity wait without the table's 30 ns, the readout 10 ns closer to the second pi/2
        assert b[2]["t"] - b[1]["t"] == pytest.approx(a[2]["t"] - a[1]["t"] - 3 * cyc(0.01), abs=1e-6)
        for j in range(2, len(b)):
            b[j]["t"] += 3 * cyc(0.01) if j == 2 else 4 * cyc(0.01)
        assert_same(a, b, tol=1e-4)          # qick rounds the swept frequency (35 Hz on the manipulate line)


CAV_RAMSEY = dict(start=0.01, step=0.01, expts=100, ramsey_freq=3.0, checkEF=False, f0g1_cavity=0, init_gf=False,
                  active_reset=False, man_reset=False, storage_reset=False, parity_meas=True, man_mode_no=1,
                  storage_ramsey=[False, 2, True], man_ramsey=[False, 0], coupler_ramsey=False,
                  custom_coupler_pulse=[[944.25], [1000], [0.316677658], [0], [1], ["flat_top"], [0.005]],
                  echoes=[False, 0], prepulse=False, postpulse=False, gate_based=False, pre_sweep_pulse=[],
                  post_sweep_pulse=[], prep_e_first=False, relax_delay=2500, man_idx=0)


def test_cavity_ramsey(cfg, dev, cal):
    from mmlab.experiments.single_qubit.t2_cavity import CavityRamseyProgram
    m1 = dev.M1
    g = int(round(0.38 / m1.gain_to_alpha * DAC))              # the port's DAC gain for alpha 0.38
    alpha = g / DAC * m1.gain_to_alpha
    p = port(cfg, CavityRamseyProgram, **dict(CAV_RAMSEY, user_defined_pulse=[True, m1.freq, g, m1.displace_sigma, 0,
                                                                              4]))
    m = mine(cal, E.cavity_ramsey(dev, Sweep(0.01, 0.01 + 0.01 * 99, 100), detuning=3.0, alpha=alpha).timeline)
    for k in (0, 1, 99):
        a, b = sched(p, cal, {"wait": k}), sched(m, cal, {"wait": k})
        # DEVIATION: the frame phase counts every wait (0.02 + start + k step); the port 360 rf step k
        off = 360 * 3.0 * (0.03 + k * cyc(0.01)) - 360 * 3.0 * 0.01 * k
        assert_same(a, b, phase_offset=lambda j: off if j == 1 else 0.0)


def test_cavity_kerr_is_the_cavity_ramsey_at_each_alpha(dev, cal):
    m = mine(cal, E.cavity_kerr(dev, Sweep(0.01, 1.0, 100), Sweep(0.2, 1.0, 5), detuning=3.0).timeline)
    for i, a in enumerate((0.2, 0.6, 1.0)):
        j = (0, 2, 4)[i]
        one = mine(cal, E.cavity_ramsey(dev, Sweep(0.01, 1.0, 100), detuning=3.0, alpha=a).timeline)
        assert_same(sched(one, cal, {"wait": 37}), sched(m, cal, {"alpha": j, "wait": 37}))


@pytest.mark.parametrize("reset", [False, True])
def test_parity_gain(dev, cal, reset):
    """Port: parity_gain, one program per parity sign, [autocal's M1 active reset: no ef reset, g and parity
    heralds] (frozen)."""
    m1 = dev.M1
    step = int(round(1.15 / m1.gain_to_alpha * DAC / 40))
    A = Sweep(0.0, step * 40 / DAC * m1.gain_to_alpha, 41)
    m = mine(cal, E.parity_gain(dev, A, reset=reset).timeline)
    for sign, s_idx in ((180, 0), (0, 1)):
        for k in (1, 40):
            a, b = FROZEN[f"parity_gain/reset={reset}/sign={sign}/gain={k}"], sched(m, cal, {"alpha": k, "sign": s_idx})
            if reset:
                # DEVIATION: the parity herald plays dev.parity (pi/2, revival, pi/2) where the port's
                # post_selection_measure played the table (10 ns gaps: the wait + 30 ns, the second pi/2 then
                # the readout 10 ns later); everything after it is 40 ns earlier
                qs = [j for j, r in enumerate(a) if r["kind"] == "pulse" and r["line"] == "qubit" and not r["cond"]]
                h1, h2 = qs[0], qs[1]
                d1 = b[h1]["t"] - a[h1]["t"]
                assert d1 == pytest.approx(-cyc(0.01), abs=1e-6)
                assert (b[h2]["t"] - b[h1]["t"]) == pytest.approx(a[h2]["t"] - a[h1]["t"] - 3 * cyc(0.01), abs=1e-6)
                for j in range(h1, len(b)):
                    b[j]["t"] += (-d1 if j == h1 else 4 * cyc(0.01) if j == h2 else 5 * cyc(0.01))
            assert_same(a, b)


def test_m1_t1(cfg, dev, cal):
    from mmlab.experiments.single_qubit.t1_cavity_mode import CavityModeT1Program
    m = mine(cal, E.m1_t1(dev, Sweep(0.0, 500.0, 51)).timeline)
    p = port(cfg, CavityModeT1Program, mode="manipulate", fock=1, readout="map", start=0.0, step=10.0, expts=51,
             active_reset=False, relax_delay=2500, man_mode_idx=1)
    for k in (0, 50):
        assert_same(sched(p, cal, {"wait": k}), sched(m, cal, {"wait": k}))
