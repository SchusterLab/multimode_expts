"""Each M1 timeline (mmlab/m1.py) against its port on the same values, pulse by pulse (mmlab.core.compile.schedule),
with the port configured as autocal's ladder and manipulate phases configure it (experiments/autocal/_ladder.py,
_manipulate.py). Differences must be listed deviations; they are checked here exactly, with the expected numbers
worked out from the deviation. Helpers and the pinned config: tests/labdev/test_sequencer_equivalence.py.

`uv run tools/test_labdev.py tests/labdev/test_m1_equivalence.py`
"""
from __future__ import annotations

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


@pytest.fixture(scope="module")
def dev(cfg):  # noqa: F811
    mm_hw = {"dacs": dict(cfg.hw.soc.dacs), "adcs": {"readout": dict(cfg.hw.soc.adcs.readout)}}
    return Device.from_values(legacy.native(cfg), mm_hw)


@pytest.fixture(scope="module")
def cal(cfg):  # noqa: F811
    return SimpleNamespace(wiring={"dacs": dict(cfg.hw.soc.dacs), "adcs": {"readout": dict(cfg.hw.soc.adcs.readout)}})


@pytest.fixture(scope="module")
def base(cfg):  # noqa: F811
    """v1's gate-table builder (what autocal's _util.pulses uses)."""
    from experiments.MM_dual_rail_base import MM_dual_rail_base
    return MM_dual_rail_base(cfg, SOCCFG)


def table(base, cfg, seq):  # noqa: F811
    return base.get_prepulse_creator(seq, cfg).pulse.tolist() if seq else []


def prep(n):
    out = []
    for i in range(n):
        out += [["multiphoton", f"g{i}-e{i}", "pi", 0], ["multiphoton", f"e{i}-f{i}", "pi", 0],
                ["multiphoton", f"f{i}-g{i + 1}", "pi", 0]]
    return out


def dac(cfg, tr, field, pulse="pi"):  # noqa: F811
    from mmlab.legacy import _ladder_parse
    key, n = _ladder_parse(tr)
    return cfg.device.multiphoton[pulse][key][field][n]


# ---- the ladder -------------------------------------------------------------------------------------------------------
RAMSEY = dict(ramsey_freq=0.2, start=0.01, step=0.05, expts=75, checkEF=False, qubit_ge_init=False, qubit_ge_after=False,
              active_reset=False, man_reset=False, storage_reset=False, pre_active_reset_pulse=False, gate_based=False,
              echoes=[False, 0], ramsey_v1_wait_clock=False, relax_delay=2500)


@pytest.mark.parametrize("tr", ["g0-e0", "e1-f1"])
def test_rung_ramsey(cfg, dev, cal, base, tr):  # noqa: F811
    from mmlab.experiments.single_qubit.t2_ramsey import RamseyProgram
    n = int(tr[1])
    pre = prep(n) + ([["multiphoton", f"g{n}-e{n}", "pi", 0]] if tr[0] == "e" else [])
    post = [["multiphoton", f"g{n}-e{n}", "pi", 0]] if tr[0] == "e" else []
    g = int(dac(cfg, tr, "gain"))
    p = port(cfg, RamseyProgram, **dict(RAMSEY, user_defined_freq=[True, dac(cfg, tr, "frequency"), g // 2,
                                                                   dac(cfg, tr, "sigma")],
                                        prepulse=bool(pre), pre_sweep_pulse=table(base, cfg, pre),
                                        postpulse=bool(post), post_sweep_pulse=table(base, cfg, post)))
    m = mine(cal, E.rung_ramsey(dev, tr, Sweep(0.01, 0.01 + 0.05 * 74, 75), detuning=0.2).timeline)
    first = 3 * n + (1 if tr[0] == "e" else 0)        # index of the first pi/2
    for k in (0, 1, 74):
        a, b = sched(p, cal, {"wait": k}), sched(m, cal, {"wait": k})
        # DEVIATIONS: the frame phase (0.02 + start + k step) and the pi/2 gain (pi / 2, not the DAC gain // 2)
        off = 360 * 0.2 * (0.03 + k * cyc(0.05)) - 360 * 0.2 * 0.05 * k
        for j in (first, first + 1):
            assert b[j]["gain"] - a[j]["gain"] == pytest.approx((g / 2 - g // 2) / DAC, abs=1e-9)
            b[j]["gain"] = a[j]["gain"]
        assert_same(a, b, phase_offset=lambda j: off if j == first + 1 else 0.0)


AMPRABI = dict(start=50, step=450, expts=72, sigma_test=None, pulse_type="gauss", checkEF=False, pulse_ge_init=False,
               pulse_ge_after=False, flat_length=0, gate_based=False, relax_delay=2500)


@pytest.mark.parametrize("tr", ["g0-e0", "g1-e1", "e1-f1"])
def test_rung_amplitude_rabi(cfg, dev, cal, base, tr):  # noqa: F811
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
def test_error_amplification(cfg, dev, cal, tr, kind, par):  # noqa: F811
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
def test_sideband_spectroscopy(cfg, dev, cal, base, n):  # noqa: F811
    from mmlab.experiments.single_qubit.pulse_probe_f0g1_spectroscopy import (
        PulseProbeF0g1SpectroscopyProgram,
    )
    pre = prep(n) + [["multiphoton", f"g{n}-e{n}", "pi", 0], ["multiphoton", f"e{n}-f{n}", "pi", 0]]
    step = (2010 - 1965) / 1499
    p = port(cfg, PulseProbeF0g1SpectroscopyProgram, start=1965, step=step, expts=1500, gain=1000, length=20.0,
             prepulse=True, pre_sweep_pulse=table(base, cfg, pre), qubit_f=False, relax_delay=2500)
    m = mine(cal, E.sideband_spectroscopy(dev, n, Sweep(1965, 1965 + step * 1499, 1500)).timeline)
    for k in (0, 777, 1499):
        assert_same(sched(p, cal, {"freq": k}), sched(m, cal, {"freq": k}))


LENRABI = dict(active_reset=False, pi_ge_before=False, pi_ef_before=False, pi_ge_after=False, err_amp_reps=0,
               swap_lossy=False, check_man_reset=[False, 0], relax_delay=2500)


def _gen_cycle(cal):
    ch = cal.wiring["dacs"]["sideband"]["ch"][0]
    return 1 / SOCCFG["gens"][ch]["f_fabric"]


@pytest.mark.parametrize("n", [0, 1])
def test_sideband_length_rabi_and_chevron(cfg, dev, cal, base, n):  # noqa: F811
    """One port program per length (and per frequency for the chevron) against the hardware sweeps. The lengths are
    whole sideband-generator cycles, so the snapped hardware step is the port's length."""
    from mmlab.experiments.single_qubit.length_rabi_f0g1_general import (
        LengthRabiF0g1GeneralProgram,
    )
    pre = prep(n) + [["multiphoton", f"g{n}-e{n}", "pi", 0], ["multiphoton", f"e{n}-f{n}", "pi", 0]]
    tr = f"f{n}-g{n + 1}"
    f0, g = dac(cfg, tr, "frequency"), int(dac(cfg, tr, "gain"))
    c = _gen_cycle(cal)
    L = Sweep(3 * c, 3 * c + 18 * c * 49, 50)
    m1 = mine(cal, E.sideband_length_rabi(dev, n, L).timeline)
    F = Sweep(f0 - 5, f0, 11)
    m2 = mine(cal, E.sideband_chevron(dev, n, F, L).timeline)
    for k in (0, 49):
        p = port(cfg, LengthRabiF0g1GeneralProgram, **dict(LENRABI, freq=f0, gain=g, length_placeholder=L.values()[k],
                                                           prepulse=True, pre_sweep_pulse=table(base, cfg, pre)))
        assert_same(sched(p, cal), sched(m1, cal, {"length": k}))
        for j in (0, 10):
            pj = port(cfg, LengthRabiF0g1GeneralProgram, **dict(LENRABI, freq=F.values()[j], gain=g,
                                                                length_placeholder=L.values()[k], prepulse=True,
                                                                pre_sweep_pulse=table(base, cfg, pre)))
            # qick rounds the swept frequency's step: point j is within 2 kHz... here 1.5 Hz of nominal
            assert_same(sched(pj, cal), sched(m2, cal, {"freq": j, "length": k}), tol=5e-6)


def test_n1_map(cfg, dev, cal):  # noqa: F811
    from mmlab.experiments.single_qubit.error_amplification_2d import (
        ErrorAmplification2DProgram,
    )
    tr = "f0-g1"
    f0, L0 = dac(cfg, tr, "frequency"), dac(cfg, tr, "length")
    c = _gen_cycle(cal)
    lo = round(0.85 * L0 / c) * c
    L = Sweep(lo, lo + 4 * 12 * c, 5)
    F = Sweep(f0 - 0.6, f0 + 0.6, 49)
    m = mine(cal, E.n1_map(dev, 0, F, L).timeline)
    for i in (0, 4):
        p = port(cfg, ErrorAmplification2DProgram, pulse_type=["multiphoton", tr, "pi", 0], parameter_to_test="frequency",
                 start=F.start, step=F.step, expts=49, n_pulses=1, override_length=float(L.values()[i]),
                 override_gain=None, phase_step_deg=0.0, active_reset=False, relax_delay=2500)
        for k in (0, 24, 48):
            assert_same(sched(p, cal, {"x": k}), sched(m, cal, {"freq": k, "length": i}))


# ---- M1 itself --------------------------------------------------------------------------------------------------------
def test_parity_delay(cfg, dev, cal, base):  # noqa: F811
    from mmlab.experiments.single_qubit.parity_delay import ParityDelayProgram
    m = mine(cal, E.parity_delay(dev, Sweep(0.01, 0.01 + 0.02 * 199, 200)).timeline)
    w = 0.01 + 0.02 * 120 + 120 * (cyc(0.02) - 0.02)     # the played (snapped) wait of point 120
    p = port(cfg, ParityDelayProgram, parity_fast=False, length_placeholder=w, active_reset=False, prepulse=True,
             gate_based=False, pre_sweep_pulse=table(base, cfg, prep(1)), man_mode_no=1, relax_delay=2500)
    a, b = sched(p, cal), sched(m, cal, {"wait": 120})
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


def test_parity_frequency(cfg, dev, cal):  # noqa: F811
    from mmlab.experiments.single_qubit.parity_freq import ParityFreqProgram
    f0 = dev.M1.freq
    F = Sweep(f0 - 30, f0 + 30, 101)
    m = mine(cal, E.parity_frequency(dev, F).timeline)
    for k in (0, 50, 100):
        p = port(cfg, ParityFreqProgram, cav_freq=float(F.values()[k]), displace=(True, 0.1, 1000),
                 const_pulse=(False, 1), man_mode_no=1, parity_fast=False, prepulse=False, relax_delay=2500)
        a, b = sched(p, cal), sched(m, cal, {"freq": k})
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


def test_cavity_ramsey(cfg, dev, cal):  # noqa: F811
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


AR = dict(active_reset=True, ef_reset=False, storage_reset=False, coupler_reset=False, pre_selection_reset=True,
          man_reset=False, use_qubit_man_reset=False, pre_selection_parity=True, ps_threshold_sigma=0)


@pytest.mark.parametrize("reset", [False, True])
def test_parity_gain(cfg, dev, cal, reset):  # noqa: F811
    from mmlab.experiments.single_qubit.parity_gain import ParityGainProgram
    m1 = dev.M1
    step = int(round(1.15 / m1.gain_to_alpha * DAC / 40))
    A = Sweep(0.0, step * 40 / DAC * m1.gain_to_alpha, 41)
    m = mine(cal, E.parity_gain(dev, A, reset=reset).timeline)
    for sign, s_idx in ((180, 0), (0, 1)):
        p = port(cfg, ParityGainProgram, **dict(manipulate=1, start=0, step=step, expts=41,
                                                displace=(True, m1.displace_sigma), const_pulse=(False, 1),
                                                phase_second_pulse=sign, parity_fast=False, prepulse=False,
                                                relax_delay=2500, **(AR if reset else dict(active_reset=False))))
        for k in (1, 40):
            a, b = sched(p, cal, {"gain": k}), sched(m, cal, {"alpha": k, "sign": s_idx})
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


def test_m1_t1(cfg, dev, cal):  # noqa: F811
    from mmlab.experiments.single_qubit.t1_cavity_mode import CavityModeT1Program
    m = mine(cal, E.m1_t1(dev, Sweep(0.0, 500.0, 51)).timeline)
    p = port(cfg, CavityModeT1Program, mode="manipulate", fock=1, readout="map", start=0.0, step=10.0, expts=51,
             active_reset=False, relax_delay=2500, man_mode_idx=1)
    for k in (0, 50):
        assert_same(sched(p, cal, {"wait": k}), sched(m, cal, {"wait": k}))
