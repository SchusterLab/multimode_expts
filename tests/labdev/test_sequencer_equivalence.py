"""Each qubit timeline (mmlab/qubit.py) against its port (mmlab/experiments/single_qubit/*) on the same values: both
programs compiled with qick 0.2.450 for the BF5 v2 image, and compared pulse by pulse in physical units with
mmlab.core.compile.schedule (line, time from the first pulse, frequency, gain, length, phase, inside a branch or
not). Zero-gain pulses (v1's phase reset) are left out. A difference must be a listed deviation: those are checked
here exactly, with the expected numbers worked out from the deviation, not taken from the code.

The echo and length Rabi ports were deleted after the device comparison (docs/labdev/sequencer.md): their schedules
on the pinned config are frozen in tests/data/sequencer_port_frozen.json (made with the ports at 86b024d), and the
timelines are compared with those frozen rows, with the same deviations.

`uv run tools/test_labdev.py tests/labdev/test_sequencer_equivalence.py`
"""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from mmlab import config, legacy
from mmlab import qubit as Q
from mmlab.core.compile import compile as tl_compile
from mmlab.core.compile import roles_of, schedule
from mmlab.core.device import Device
from mmlab.core.mock import snapshot_soccfg
from mmlab.core.pulse import Sweep
from slab import AttrDict

SOCCFG = snapshot_soccfg()
F = SOCCFG["tprocs"][0]["f_time"]            # tProc clock (MHz)


FROZEN = json.loads((Path(__file__).parents[1] / "data" / "sequencer_port_frozen.json").read_text())


def cyc(t):
    return round(t * F) / F


@pytest.fixture(scope="module")
def cfg():
    return config.pinned()


@pytest.fixture(scope="module")
def cal(cfg):
    """The device model on the same values the ports get (legacy.native of the pinned v1 cfg), and the wiring."""
    mm_hw = {"dacs": dict(cfg.hw.soc.dacs), "adcs": {"readout": dict(cfg.hw.soc.adcs.readout)}}
    return SimpleNamespace(q=Device.from_values(legacy.native(cfg), mm_hw).q, wiring=mm_hw)


def with_expt(cfg, **expt):
    c = AttrDict(deepcopy({k: v for k, v in cfg.items() if not k.startswith("_")}))
    c.device.storage._ds_storage = cfg.device.storage._ds_storage
    c.device.storage._ds_floquet = cfg.device.storage._ds_floquet
    c._multiphoton = cfg.get("_multiphoton")
    c.expt = AttrDict(dict(qubits=[0], qubit=0, reps=1, rounds=1, **expt))
    return c


def port(cfg, cls, **expt):
    return cls(SOCCFG, with_expt(cfg, **expt))


def mine(cal, tl):
    return tl_compile(tl, SOCCFG, cal.wiring, reps=1)[0]


def sched(prog, cal, index=None):
    rows = [r for r in schedule(prog, index, roles_of(cal.wiring)) if not (r["kind"] == "pulse" and r["gain"] == 0)]
    t0 = rows[0]["t"]
    return [dict(r, t=r["t"] - t0) for r in rows]


def assert_same(a, b, phase_offset=None, skip_t=(), tol=1e-6):
    """Pulse lists equal; phase_offset(k) -> expected (mine - port) phase of row k, in degrees, mod 360."""
    assert [(r["kind"], r.get("line"), bool(r["cond"])) for r in a] == \
           [(r["kind"], r.get("line"), bool(r["cond"])) for r in b], "different pulse sequence"
    for k, (x, y) in enumerate(zip(a, b)):
        if k not in skip_t:
            assert abs(x["t"] - y["t"]) < tol, f"row {k} ({x.get('line')}): t {x['t']} vs {y['t']}"
        if x["kind"] == "branch":
            assert (x["test"], x["arg1"], x["threshold"]) == (y["test"], y["arg1"], y["threshold"]), f"row {k}: branch"
        if x["kind"] != "pulse":
            continue
        for par in ("freq", "gain", "length"):
            if x[par] is not None or y[par] is not None:
                assert abs(x[par] - y[par]) < tol, f"row {k} ({x['line']}): {par} {x[par]} vs {y[par]}"
        dph = (y["phase"] - x["phase"] - (phase_offset(k) if phase_offset else 0.0)) % 360
        assert min(dph, 360 - dph) < 1e-3, f"row {k} ({x['line']}): phase {x['phase']} vs {y['phase']}"


# ---- the port configs (autocal's step settings, mmlab/../experiments/autocal/_qubit.py) ---------------------------
RAMSEY = dict(ramsey_freq=1.0, start=0.01, step=0.1, expts=101, checkEF=False, qubit_ge_init=False, qubit_ge_after=False,
              user_defined_freq=[False, 0, 0, 0], active_reset=False, man_reset=False, storage_reset=False,
              prepulse=False, postpulse=False, pre_active_reset_pulse=False, gate_based=False, echoes=[False, 0],
              ramsey_v1_wait_clock=False, relax_delay=2500)


@pytest.mark.parametrize("transition", ["ge", "ef"])
def test_ramsey(cfg, cal, transition):
    from mmlab.experiments.single_qubit.t2_ramsey import RamseyProgram
    ef = transition == "ef"
    p = port(cfg, RamseyProgram, **dict(RAMSEY, checkEF=ef, qubit_ge_init=ef, qubit_ge_after=ef))
    m = mine(cal, Q.ramsey(cal.q, Sweep(0.01, 0.01 + 0.1 * 100, 101), detuning=1.0, transition=transition).timeline)
    step = cyc(0.1)
    first = 1 if ef else 0            # index of the first pi/2 in the list
    for k in (0, 1, 50, 100):
        a, b = sched(p, cal, {"wait": k}), sched(m, cal, {"wait": k})
        # DEVIATION: the frame counts every wait since the first pi/2 (0.01 + start + 0.01) and the snapped step;
        # the port: 360 rf step k
        off = 360 * 1.0 * (0.02 + 0.01 + k * step) - 360 * 1.0 * 0.1 * k
        assert_same(a, b, phase_offset=lambda j: off if j == first + 1 else 0.0)


def test_ramsey_with_active_reset(cfg, cal):
    from mmlab.experiments.single_qubit.t2_ramsey import RamseyProgram
    p = port(cfg, RamseyProgram, **dict(RAMSEY, active_reset=True, ef_reset=True, pre_selection_reset=False))
    m = mine(cal, Q.ramsey(cal.q, Sweep(0.01, 10.01, 101), 1.0, active_reset_first=True).timeline)
    a, b = sched(p, cal, {"wait": 3}), sched(m, cal, {"wait": 3})
    assert sum(1 for r in b if r["cond"]) == 2, "two conditional pi pulses (ge and ef reset)"
    off = 360 * (0.03 + 3 * cyc(0.1)) - 360 * 0.1 * 3
    i2 = [k for k, r in enumerate(b) if r["kind"] == "pulse" and r["line"] == "qubit" and not r["cond"]][-1]
    assert_same(a, b, phase_offset=lambda j: off if j == i2 else 0.0)


def test_ramsey_v1_wait_clock_is_the_only_other_difference(cfg, cal):
    """The port's default plays v1's 7.1 % short wait; the timeline plays the labelled one."""
    from mmlab.experiments.single_qubit.t2_ramsey import RamseyProgram
    p = port(cfg, RamseyProgram, **dict(RAMSEY, ramsey_v1_wait_clock=True))
    m = mine(cal, Q.ramsey(cal.q, Sweep(0.01, 10.01, 101), 1.0).timeline)
    a, b = sched(p, cal, {"wait": 100}), sched(m, cal, {"wait": 100})
    # port: v1 cycles of the 399.36 MHz generator clock counted as 430.08 MHz tProc cycles, then snapped to v2 cycles
    v1 = lambda t: cyc(round(t * 399.36) / 430.08)
    gap = b[1]["t"] - a[1]["t"]
    assert gap == pytest.approx((cyc(0.01) + 100 * cyc(0.1)) - (v1(0.01) + 100 * v1(0.1)), abs=1e-6)
    assert gap == pytest.approx(10.0 * (1 - 399.36 / 430.08), rel=0.06)     # about 0.71 us at a 10 us wait


@pytest.mark.parametrize("transition", ["ge", "ef"])
def test_t1(cfg, cal, transition):
    from mmlab.experiments.single_qubit.t1 import T1Program
    ef = transition == "ef"
    p = port(cfg, T1Program, start=0, step=20, expts=100, qubit_ef=ef, relax_delay=2500)
    m = mine(cal, Q.t1(cal.q, Sweep(0, 20 * 99, 100), transition).timeline)
    for k in (0, 7, 99):
        a, b = sched(p, cal, {"wait": k}), sched(m, cal, {"wait": k})
        if not ef:
            assert_same(a, b)
        else:
            # DEVIATION: the closing pi_ge ends before the readout (port: they start together)
            assert b[3]["t"] - a[3]["t"] == pytest.approx(4 * cal.q.ge.pi().envelope.sigma, abs=3e-3)
            assert_same(a[:3], b[:3])


@pytest.mark.parametrize("transition", ["ge", "ef"])
def test_amplitude_rabi(cfg, cal, transition):
    from mmlab.experiments.single_qubit.amplitude_rabi import AmplitudeRabiProgram
    ef = transition == "ef"
    sigma = cal.q.ge.pi().envelope.sigma         # autocal's amprabi_pre: sigma_test = pi_ge sigma for both
    p = port(cfg, AmplitudeRabiProgram, start=0, step=120, expts=151, checkEF=ef, pulse_ge_init=ef, pulse_ge_after=ef,
             pulse_type="gauss", sigma_test=sigma, prepulse=False, postpulse=False, relax_delay=2500)
    m = mine(cal, Q.amplitude_rabi(cal.q, Sweep(0, 120 * 150 / 32766, 151), transition, sigma=sigma).timeline)
    for k in (0, 75, 150):
        assert_same(sched(p, cal, {"gain": k}), sched(m, cal, {"gain": k}), tol=2e-5)


def test_qubit_spectroscopy_ge(cfg, cal):
    from mmlab.experiments.single_qubit.pulse_probe_spectroscopy import (
        PulseProbeSpectroscopyProgram,
    )
    f0 = cal.q.ge.freq - 50
    p = port(cfg, PulseProbeSpectroscopyProgram, start=f0, step=0.1, expts=1000, length=1, gain=100, sigma=0.1,
             prepulse=False, relax_delay=250)
    m = mine(cal, Q.qubit_spectroscopy(cal.q, Sweep(f0, f0 + 0.1 * 999, 1000), gain=100 / 32766, length=1.0).timeline)
    for k in (0, 500, 999):
        assert_same(sched(p, cal, {"freq": k}), sched(m, cal, {"freq": k}))


def test_qubit_spectroscopy_ef(cfg, cal):
    from mmlab.experiments.single_qubit.pulse_probe_ef_spectroscopy import (
        PulseProbeEFSpectroscopyProgram,
    )
    f0 = cal.q.ef.freq - 12.5
    p = port(cfg, PulseProbeEFSpectroscopyProgram, start=f0, step=0.05, expts=500, length=1, gain=100, qubit_f=False,
             relax_delay=500)
    m = mine(cal, Q.qubit_spectroscopy(cal.q, Sweep(f0, f0 + 0.05 * 499, 500), 100 / 32766, 1.0, "ef").timeline)
    for k in (0, 499):
        a, b = sched(p, cal, {"freq": k}), sched(m, cal, {"freq": k})
        # DEVIATION: readout phase calibrated (port: v1's 0). v1's 0.0465 us wait and the 0.05 us here are both
        # 20 tProc cycles.
        ro_phase = cal.q.readout.phase
        assert_same(a, b, phase_offset=lambda j: ro_phase if j == 3 else 0.0)


def test_resonator_spectroscopy(cfg, cal):
    """The port runs one program per frequency; the timeline sweeps it. Point k of the timeline = the port's program
    at that frequency."""
    from mmlab.experiments.single_qubit.resonator_spectroscopy import (
        ResonatorSpectroscopyProgram,
    )
    f0 = cal.q.readout.freq - 0.75
    scan = Q.resonator_spectroscopy(cal.q, Sweep(f0, f0 + 1.5 * 249 / 250, 250))
    m = mine(cal, scan.timeline)
    for k in (0, 125, 249):
        c = with_expt(cfg, frequency=f0 + 1.5 / 250 * k, pulse_e=False, pulse_f=False, pulse_cavity=False,
                      relax_delay=50)
        for key in ("readout", "qubit"):        # the v1 acquire() reduces the per-qubit lists first
            for kk, v in list(c.device[key].items()):
                if isinstance(v, list):
                    c.device[key][kk] = v[0]
        p = ResonatorSpectroscopyProgram(SOCCFG, c)
        a, b = sched(p, cal, {"freq": k}), sched(m, cal, {"freq": k})
        # DEVIATION: a hardware frequency sweep: qick rounds the step, so point k is off the nominal frequency by
        # less than 2 kHz (the scan's x is the played frequency, from the compiler)
        assert abs(a[0]["freq"] - b[0]["freq"]) < 2e-3
        b[0]["freq"] = a[0]["freq"]
        assert_same(a, b, tol=2e-6)


@pytest.mark.parametrize("cpmg", [False, True])
def test_echo(cfg, cal, cpmg):
    """Port (frozen): start=0, step=2.0, expts=51, num_pi=1, cp=not cpmg, cpmg, ramsey_freq=0.5, relax_delay=2500."""
    m = mine(cal, Q.echo(cal.q, Sweep(0, 100, 51), detuning=0.5, cpmg=cpmg).timeline)
    for k in (0, 25, 50):
        # DEVIATION: the phase follows the snapped half-wait step (2 x 1 us snapped), the port the nominal 2 us step
        off = 360 * 0.5 * 2 * k * cyc(1.0) - 360 * 0.5 * 2.0 * k
        assert_same(FROZEN[f"echo/cpmg={cpmg}/wait={k}"], sched(m, cal, {"wait": k}),
                    phase_offset=lambda j: off if j == 2 else 0.0)


@pytest.mark.parametrize("reset", [False, True])
def test_single_shot(cfg, cal, reset):
    """State 0 of the timeline = the port's g program, state 1 = its e program."""
    from mmlab.experiments.single_qubit.single_shot import HistogramProgram
    m = mine(cal, Q.single_shot(cal.q, active_reset_first=reset).timeline)
    ar = dict(active_reset=reset, ef_reset=True, man_reset=False, storage_reset=False, pre_selection_reset=True)
    for state, (e, f) in enumerate([(False, False), (True, False)]):
        p = port(cfg, HistogramProgram, pulse_e=e, pulse_f=f, prepulse=False, relax_delay=2500, **ar)
        a, b = sched(p, cal), sched(m, cal, {"state": state})
        if reset and state == 0:
            # DEVIATION: the g shot plays a zero-gain pi (not listed), so its readout comes one pi length later
            assert b[-1]["t"] - a[-1]["t"] == pytest.approx(cyc(4 * cal.q.ge.pi().envelope.sigma), abs=3e-3)
            assert b[-2]["t"] - a[-2]["t"] == pytest.approx(b[-1]["t"] - a[-1]["t"], abs=1e-9)
            assert_same(a, b, skip_t=(len(a) - 2, len(a) - 1))
        else:
            assert_same(a, b)


@pytest.mark.parametrize("kind,parameter,transition", [("pi", "gain", "ge"), ("hpi", "gain", "ge"),
                                                       ("pi", "gain", "ef"), ("pi", "frequency", "ge")])
def test_error_amplification(cfg, cal, kind, parameter, transition):
    from mmlab.experiments.single_qubit.error_amplification import (
        ErrorAmplificationProgram,
    )
    t = getattr(cal.q, transition)
    if parameter == "gain":
        g = (t.pi().gain if kind == "pi" else t.hpi().gain) * 32766
        start, step = int(g * 0.9), int(g * 0.01)
        x = Sweep(start / 32766, (start + step * 20) / 32766, 21)
    else:
        start, step = t.freq - 0.5, 0.05
        x = Sweep(start, start + step * 20, 21)
    scan = Q.error_amplification(cal.q, x, transition, kind, parameter, n_max=3)
    for n in (1, 3):
        p = port(cfg, ErrorAmplificationProgram, parameter_to_test=parameter, pulse_type=["qubit", transition, kind, 0],
                 start=start, step=step, expts=21, n_pulses=n, active_reset=False, relax_delay=2500)
        m = mine(cal, scan.outer.build(n))
        for k in (0, 20):
            a, b = sched(p, cal, {"x": k}), sched(m, cal, {"x": k})
            assert len(a) == len(b)
            assert_same(a, b, tol=2e-5)


@pytest.mark.parametrize("transition,repeat", [("ge", 1), ("ge", 3), ("ef", 1)])
def test_length_rabi_gauss(cfg, cal, transition, repeat):
    """Port (frozen): start=0.01, step=0.01, expts=20, length_placeholder=L, pulse_type="gauss", checkEF=pulse_ge=ef,
    repeat_time, relax_delay=2500."""
    scan = Q.length_rabi(cal.q, Sweep(0.01, 0.2, 20), transition, repeat_time=repeat)
    for L in (0.01, 0.1):
        assert_same(FROZEN[f"length_rabi_gauss/{transition}/repeat={repeat}/L={L}"],
                    sched(mine(cal, scan.outer.build(L)), cal))


def test_length_rabi_const(cfg, cal):
    """The port ran a const pulse per program; the timeline sweeps its length in hardware (point k = program k).
    Port (frozen): start=0.02, step=8/F, expts=20, length_placeholder=0.02 + 8/F k, gain=0.05 x 32766, ge only."""
    m = mine(cal, Q.length_rabi(cal.q, Sweep(0.02, 0.02 + 8 / F * 19, 20), pulse_type="const", gain=0.05).timeline)
    for k in (0, 19):
        assert_same(FROZEN[f"length_rabi_const/k={k}"], sched(m, cal, {"length": k}), tol=2e-5)
