"""Each storage timeline (mmlab/storage.py) against its port on the same values, pulse by pulse
(mmlab.core.compile.schedule), with the port configured as autocal's storage and floquet phases configure it
(experiments/autocal/_storage.py, _floquet.py). Differences must be listed deviations; they are checked here exactly.
Helpers and the pinned config: tests/labdev/test_sequencer_equivalence.py.

`uv run tools/test_labdev.py tests/labdev/test_storage_equivalence.py`
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from mmlab import legacy
from mmlab import storage as S
from mmlab.core.device import Device
from mmlab.core.pulse import Sweep
from tests.labdev.test_sequencer_equivalence import (  # noqa: F401
    SOCCFG,
    assert_same,
    cfg,
    mine,
    port,
    sched,
)

DAC = 32766
ROW = "M1-S4"


@pytest.fixture(scope="module")
def dev(cfg):
    mm_hw = {"dacs": dict(cfg.hw.soc.dacs), "adcs": {"readout": dict(cfg.hw.soc.adcs.readout)}}
    return Device.from_values(legacy.native(cfg), mm_hw)


@pytest.fixture(scope="module")
def cal(cfg):
    return SimpleNamespace(wiring={"dacs": dict(cfg.hw.soc.dacs), "adcs": {"readout": dict(cfg.hw.soc.adcs.readout)}})


@pytest.fixture(scope="module")
def base(cfg):
    from experiments.MM_dual_rail_base import MM_dual_rail_base
    return MM_dual_rail_base(cfg, SOCCFG)


def table(base, cfg, seq):
    return base.get_prepulse_creator(seq, cfg).pulse.tolist() if seq else []


def ladder_tables(base, cfg):
    """autocal's stor_spec_pre / stor_rabi_pre: prep_photon(1) before, its last two pulses reversed after."""
    prep = list(base.prep_man_photon(man_no=1, photon_no=1))
    return table(base, cfg, prep), table(base, cfg, prep[-1:-3:-1])


def test_storage_spectroscopy(cfg, dev, cal, base):
    """Port: rf_flux_spectroscopy_f0g1 with stor_spec_pre (gain 1000, 5 us, 0.08 MHz steps), one program per point."""
    from mmlab.experiments.single_qubit.rf_flux_spectroscopy_f0g1 import FluxSpectroscopyF0g1Program
    pre, post = ladder_tables(base, cfg)
    f0 = dev[ROW].swap.freq - 0.08 * 200
    scan = S.storage_spectroscopy(dev, 4, Sweep(f0, f0 + 0.08 * 399, 400), gain=1000 / DAC, length=5.0, relax=500.0)
    m = mine(cal, scan.timeline)
    for k in (0, 200, 399):
        b = sched(m, cal, {"freq": k})
        i = [j for j, r in enumerate(b) if r["kind"] == "pulse" and r["line"] == "flux_low"][0]
        # qick rounds the swept frequency's step: point k is played within 80 Hz of nominal; the port gets the played one
        assert b[i]["freq"] == pytest.approx(f0 + 0.08 * k, abs=1e-4)
        kw = dict(flux_drive=["low", 0, 1000, 5.0], frequency=b[i]["freq"], pre_sweep_pulse=pre, post_sweep_pulse=post,
                  prepulse=True, postpulse=True, active_reset=False, relax_delay=500)
        assert_same(sched(port(cfg, FluxSpectroscopyF0g1Program, flux_v1_length_clock=False, **kw), cal), b, tol=2e-6)
        # DEVIATION: the port's default plays the flux pulse in v1 tProc cycles on the v2 generator (7.7 % longer)
        v1 = sched(port(cfg, FluxSpectroscopyF0g1Program, **kw), cal)
        assert v1[i]["length"] / b[i]["length"] == pytest.approx(430.08 / 399.36, rel=2e-3)


def _general(cfg, base, length, freq, gain_dac):
    from mmlab.experiments.single_qubit.sideband_general import SidebandGeneralProgram
    pre, post = ladder_tables(base, cfg)
    return port(cfg, SidebandGeneralProgram, flux_drive=["low", freq, gain_dac, length], freq=freq, gain=gain_dac,
                length_placeholder=length, prepulse=True, postpulse=True, pre_sweep_pulse=pre, post_sweep_pulse=post,
                active_reset=False, update_post_pulse_phase=[False, 0], relax_delay=2500)


def test_storage_length_rabi_and_chevron(cfg, dev, cal, base):
    """Port: sideband_general with stor_rabi_pre, one program per length (and per frequency for the chevron,
    autocal's SweepRunner). The timeline's plateau is a hardware sweep on whole generator cycles: compare at the played
    lengths."""
    sw = dev[ROW].swap
    gain_dac = int(round(sw.gain * DAC))
    f = 1 / SOCCFG["gens"][1]["f_fabric"]
    L = Sweep(0.02, 0.02 + 40 * f * 49, 50)                                  # steps of 40 generator cycles
    rabi = mine(cal, S.storage_length_rabi(dev, 4, L, gain=gain_dac / DAC).timeline)
    for k in (0, 25, 49):
        played = [r for r in sched(rabi, cal, {"length": k}) if r.get("line") == "flux_low"][0]["length"]
        assert_same(sched(_general(cfg, base, played, sw.freq, gain_dac), cal), sched(rabi, cal, {"length": k}))
    F = Sweep(sw.freq - 0.6, sw.freq + 0.6, 11)
    chev = mine(cal, S.storage_chevron(dev, 4, F, L, gain=gain_dac / DAC).timeline)
    for i, k in ((0, 0), (5, 30), (10, 49)):
        rows = sched(chev, cal, {"freq": i, "length": k})
        fl = [r for r in rows if r.get("line") == "flux_low"][0]
        assert_same(sched(_general(cfg, base, fl["length"], fl["freq"], gain_dac), cal), rows, tol=2e-6)


@pytest.mark.parametrize("par", ["frequency", "gain"])
def test_storage_error_amplification(cfg, dev, cal, par):
    """Port: error_amplification, pulse type ['storage', 'M1-S4', 'pi', 0] (autocal storage.<row>.ea_*), rows N = 0
    and 4."""
    from mmlab.experiments.single_qubit.error_amplification import ErrorAmplificationProgram
    sw = dev[ROW].swap
    if par == "gain":
        c = int(round(sw.gain * DAC))
        start, step = c - 1000, 27
        x = Sweep(start / DAC, (start + step * 74) / DAC, 75)
    else:
        start, step = sw.freq - 0.15, 0.3 / 74
        x = Sweep(start, start + step * 74, 75)
    for n in (0, 4):
        p = port(cfg, ErrorAmplificationProgram, pulse_type=["storage", ROW, "pi", 0], parameter_to_test=par,
                 start=start, step=step, expts=75, n_pulses=n, active_reset=False, relax_delay=2500)
        scan = S.storage_error_amplification(dev, 4, x, parameter=par, n_max=n, n_start=n)
        m = mine(cal, scan.outer.build(n))
        for k in (0, 74):
            assert_same(sched(p, cal, {"x": k}), sched(m, cal, {"x": k}), tol=2e-6)
    assert scan.meta["final"] == "e"


@pytest.mark.parametrize("par", ["frequency", "gain"])
def test_floquet_error_amplification_with_the_full_active_reset(cfg, dev, cal, par):
    """Port: error_amplification, pulse type ['floquet', 'M1-S4', 'pi/40', 0], autocal's floquet settings: active
    reset with the M1 dump (chi-dressed offsets) and the S4 dump, scramble_sync_cycles 2. Row N = 1 (80 pulses)."""
    from mmlab.experiments.single_qubit.error_amplification import ErrorAmplificationProgram
    fl = dev[ROW].floquet
    if par == "gain":
        c = int(round(fl.gain * DAC))
        start, step = c - 500, 16
        x = Sweep(start / DAC, (start + step * 59) / DAC, 60)
    else:
        start, step = fl.freq - 0.05, 0.1 / 49
        x = Sweep(start, start + step * 49, 50)
    p = port(cfg, ErrorAmplificationProgram, pulse_type=["floquet", ROW, f"pi/{fl.pi_frac}", 0], parameter_to_test=par,
             start=start, step=step, expts=x.n, n_pulses=1, active_reset=True, man_reset=True, storage_reset=[4],
             ef_reset=True, pre_selection_reset=False, reset_dump_mode=2, dump_reset_iter_num=1,
             scramble_sync_cycles=2, relax_delay=200)
    m = mine(cal, S.floquet_error_amplification(dev, 4, x, parameter=par, n_max=1, n_start=1).outer.build(1))
    for k in (0, x.n - 1):
        a, b = sched(p, cal, {"x": k}), sched(m, cal, {"x": k})
        assert sum(1 for r in b if r["kind"] == "branch") == 2
        # the train, the S4 dump swap and the four M1 dump pulses (flux_high: generator 1 too, named flux_low here)
        assert sum(1 for r in b if r.get("line") == "flux_low") == 2 * fl.pi_frac + 1 + 4
        assert_same(a, b, tol=2e-6)


# the old autocal's phase-matrix expt (experiments/autocal/_floquet.py STARK, guan's 11-07 cell 9 st_defaults)
STARK = dict(expts=1, reps=100, rounds=1, qubits=[0], f0g1_cavity=1, init_stor=0, ro_stor=0,
             n_pulses=[0, 8, 16, 24, 32, 40], swept_params=["n_pulse", "advance_phase"], normalize=False,
             active_reset=True, man_reset=True, storage_reset=False, prepulse=True, postpulse=True, init_fock=True,
             relax_delay=100, avoid_yoko=False)


@pytest.mark.parametrize("n", [0, 8])
def test_stark_amplification(cfg, dev, cal, n):
    """Port: SidebandStarkAmplification with autocal's settings (active reset with the M1 dump and the dumps of A
    and B, init_fock, readout 'qubit'), one program per (n, phase): the timeline's phase is a hardware sweep on the
    frame coupling B -> A."""
    from mmlab.calib.acceptance import floquet_settings
    from experiments.qsim.notebook_helpers.defaults import ACTIVE_RESET_DEFAULTS
    from mmlab.experiments.qsim.sideband_stark import SidebandStarkAmplificationProgram
    adv = Sweep(-3.0, 3.0, 51)
    scan = S.stark_amplification(dev, 4, 6, adv, n_pulses=(n,))
    m = mine(cal, scan.outer.build(n))
    for k in (0, 37, 50):
        expt = dict(STARK, **ACTIVE_RESET_DEFAULTS, **floquet_settings(2), stor_A=4, stor_B=6, n_pulse=n,
                    advance_phase=float(adv.values()[k]), storage_reset=[4, 6])
        for k_ in ("n_pulses", "reps", "rounds", "qubits"):
            expt.pop(k_)
        p = port(cfg, SidebandStarkAmplificationProgram, **expt)
        a, b = sched(p, cal), sched(m, cal, {"advance": k})
        assert_same(a, b, tol=2e-6)
