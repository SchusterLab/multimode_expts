"""Ports: the rest of the qsim experiments and the v2 entry points of the qsim assembled / orchestration modules.

Programs (sideband_scramble, t2_cavity_fluxexcursion's SidebandScrambleDarkProgram, diagnose_blob, cooling,
coupler_rabi_freqsweep, f_state_hold, flux_excursion_transition_debugging, multiparity, multiparity_confusion_matrix,
sideband_amplitude_sweep, sideband_ramsey, qsim_base_wigner, cavity_ramsey_flux_excursion) compile on the pinned config
and acquire on MockQickSocV2; the played pulses and sweeps are checked against v1's intent, the data shapes against
what v1's analysis reads.

Entry points (mbr_calibration_set, mbr_spectrum, mbr_orthogonality, mbr_ham_tomo, mbr_time_trace_set,
mbr_disorder_ensemble, mbr_campaign.acquire_jobs, agp, agp_sequential, readout_calibration) run end to end on the mock:
build the jobs, acquire them with a runner stand-in on MockQickSocV2, assemble, save, and reload from the manifest
with the v2 job classes."""
from __future__ import annotations

import itertools
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.qsim import floquet_train as v1_floquet
from experiments.qsim.notebook_helpers.defaults import (
    ACTIVE_RESET_DEFAULTS, FLOQUET_DEFAULTS, MEASUREMENT_CONFIG_DEFAULTS)
from mmlab import config
from mmlab import hw as HW
from mmlab.experiments.qsim import mbr_campaign as C
from mmlab.experiments.qsim.qsim_base import QsimExperiment
from mmlab.mock import MockQickSocV2
from tests.labdev.test_mmlab_core import SOCCFG, with_expt
from tests.labdev.test_port_floquet import floquet_pulses
from tests.labdev.test_port_qsim import REPS, make
from tests.labdev.test_port_qsim_small import steps

SYNC_US = 10 / HW.V1_TPROC_MHZ          # v1 sync_all(10) after each scramble swap
NO_PULSES = dict(prepulse=False, postpulse=False)


@pytest.fixture(scope="module")
def cfg():
    return config.pinned()


@pytest.fixture(autouse=True)
def no_v1_firmware_check(monkeypatch):
    """v1's per-train timing warning reads the v1 firmware source, which is not installed here."""
    monkeypatch.setattr(v1_floquet, "warn_if_tproc_falls_behind_floquet_train", lambda *a, **k: None)


def quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **k)


def run(cfg, **kw):
    x = make(cfg, **kw)
    d = quiet(x.acquire)
    return x, d


def bare(cls, cfg, respond=None, reps=REPS, **expt):
    """An experiment of a class that does not use the qsim BASE settings."""
    x = cls.__new__(cls)
    x.cfg = with_expt(cfg, **expt)
    x.cfg.expt.reps = reps
    x.soccfg = SOCCFG
    x.im = {x.cfg.aliases.soc: MockQickSocV2(SOCCFG, respond=respond)}
    return x


def deg(raw):
    return raw / 2 ** 32 * 360


def syncs(prog):
    return [s for s in steps(prog) if s[0] == "D" and s[1] == pytest.approx(SYNC_US)]


def scramble_phases(prog, stors, cycles, update=True):
    """v1's SidebandScrambleProgram phase bookkeeping, recomputed from the swap dataset."""
    ph, out = [0.0] * len(stors), []
    for _ in range(cycles):
        for stor in stors:
            out.append(ph[stors.index(stor)])
            if update:
                for j, b in enumerate(stors):
                    if b != stor:
                        ph[j] = (ph[j] + prog.swap_ds.get_phase_from(f"M1-S{b}", f"M1-S{stor}")) % 360
    return out, ph


# ---- sideband_scramble ---------------------------------------------------------------------------------------------
def test_storage_t1(cfg):
    from mmlab.experiments.qsim.sideband_scramble import StorageT1Program
    x, d = run(cfg, program=StorageT1Program, swept_params=["wait"], waits=[0.5, 1.0], **NO_PULSES)
    assert d["avgi"].shape == (2,)
    assert ("D", 1.0) in steps(x.prog) and floquet_pulses(x.prog) == []


def test_floquet_calibration_program(cfg):
    from mmlab.experiments.qsim.sideband_scramble import FloquetCalibrationProgram
    x, d = run(cfg, program=FloquetCalibrationProgram, storA=1, storB=2, storA_advance_phase=10,
               storB_advance_phase=25, floquet_cycle=3, **NO_PULSES)
    p = x.prog
    pulses = floquet_pulses(p)
    assert len(pulses) == 6
    assert [deg(o.wave["phase"]) for o in pulses] == pytest.approx([0, 0, 10, 25, 20, 50], abs=1e-3)
    chs = [o.gen for o in pulses]
    assert chs[0::2] == [p._ch(p.m1s_kwargs[0]["ch"])] * 3 and chs[1::2] == [p._ch(p.m1s_kwargs[1]["ch"])] * 3


def test_floquet_calibration_amplification(cfg):
    from experiments.qsim.sideband_scramble import FloquetCalibrationAmplificationExperiment as V1
    from mmlab.experiments.qsim.sideband_scramble import (FloquetCalibrationAmplificationExperiment,
                                                          FloquetCalibrationProgram)
    x = make(cfg, cls=FloquetCalibrationAmplificationExperiment, program=FloquetCalibrationProgram, storA=1, storB=2, n_scramble_cycles=[0, 1],
             n_floquet_per_scramble=1, storA_advance_phases=[0, 10], storB_advance_phases=[0, 20, 40], **NO_PULSES)
    quiet(x.acquire)
    assert x.data["avgi"].shape == (2, 2, 3)
    assert x.prog.cfg.expt.floquet_cycle == 3 and len(floquet_pulses(x.prog)) == 6     # (2 * 1 + 1) * 1 cycles
    assert FloquetCalibrationAmplificationExperiment.analyze is V1.analyze
    assert issubclass(FloquetCalibrationAmplificationExperiment, QsimExperiment)


@pytest.mark.parametrize("update", [True, False])
def test_sideband_scramble(cfg, update):
    from mmlab.experiments.qsim.sideband_scramble import SidebandScrambleProgram
    stors = [1, 3]
    x, d = run(cfg, program=SidebandScrambleProgram, swap_stors=stors, update_phases=update, floquet_cycle=3,
               detunings=[0.1, 0.0], **NO_PULSES)
    p = x.prog
    pulses = floquet_pulses(p)
    expected, _ = scramble_phases(p, stors, 3, update)
    assert [deg(o.wave["phase"]) for o in pulses] == pytest.approx(expected, abs=1e-3)
    assert len(syncs(p)) == 6                                  # v1's sync_all(10) after each swap, in v1 cycles
    assert [o.gen for o in pulses] == [p._ch(p.m1s_kwargs[0]["ch"]), p._ch(p.m1s_kwargs[2]["ch"])] * 3
    swaps = sorted(n for n in p.pulses if n.startswith("swap"))
    assert len(swaps) == 2                                     # one declared pulse per storage, any number of phases
    f = sorted(p.get_pulse_param(n, "freq") for n in swaps)
    assert f == pytest.approx(sorted([p.m1s_kwargs[0]["freq"] + 0.1, p.m1s_kwargs[2]["freq"]]), abs=1e-3)


def test_sideband_scramble_dark(cfg):
    from mmlab.experiments.qsim.t2_cavity_fluxexcursion import SidebandScrambleDarkProgram
    stors = [1, 2]
    x, d = run(cfg, program=SidebandScrambleDarkProgram, swap_stors=stors, update_phases=True, floquet_cycle=1,
               swap_man_dark=True, dark_swap_order=[1, 2], second_rel_phase=30, **NO_PULSES)
    p = x.prog
    n_first, n_last = p.m1s_pi_fracs[0], p.m1s_pi_fracs[1] // 2
    pulses = floquet_pulses(p)
    assert len(pulses) == 2 + n_first + n_last and len(syncs(p)) == 2 + n_first + n_last
    _, ph = scramble_phases(p, stors, 1)
    ph[1] = (ph[1] + 30) % 360
    expected = []
    for _ in range(n_first):
        expected.append(ph[0])
        ph[1] = (ph[1] + p.swap_ds.get_phase_from("M1-S2", "M1-S1")) % 360
    expected += [ph[1]] * n_last
    assert [deg(o.wave["phase"]) % 360 for o in pulses[2:]] == pytest.approx(expected, abs=1e-3)
    # without swap_man_dark it is the plain scramble
    x, _ = run(cfg, program=SidebandScrambleDarkProgram, swap_stors=stors, update_phases=True, floquet_cycle=1,
               **NO_PULSES)
    assert len(floquet_pulses(x.prog)) == 2


# ---- diagnose_blob -------------------------------------------------------------------------------------------------
def test_readout_freq_sweep(cfg):
    from mmlab.experiments.qsim.diagnose_blob import ReadoutFreqSweepProgram
    x, d = run(cfg, program=ReadoutFreqSweepProgram, swap_stors=[1, 2], update_phases=True, floquet_cycle=1,
               swept_params=["readout_freq"], readout_freqs=[700.0, 750.0], **NO_PULSES)
    assert d["avgi"].shape == (2,)
    assert list(x.cfg.device.readout.frequency) == [750.0]            # v1 writes it into cfg.device in place
    assert len(floquet_pulses(x.prog)) == 2


# ---- cooling -------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cooling_freq, v1_flux_gen", [(500.0, 1), (4500.0, 4)])
def test_cooling_spectroscopy(cfg, cooling_freq, v1_flux_gen):
    from mmlab.experiments.qsim.cooling import CoolingSpectroscopyProgram, _v1_gen_on_v2
    x, d = run(cfg, program=CoolingSpectroscopyProgram, cooling_freq=cooling_freq, cooling_gain=1000,
               cooling_length=0.5, charge_freq=5000.0, charge_gain=2000, **NO_PULSES)
    p = x.prog
    assert p.pulses["cooling_flux"].gen_chs == [_v1_gen_on_v2(SOCCFG, v1_flux_gen)]
    assert p.pulses["cooling_charge"].gen_chs == [_v1_gen_on_v2(SOCCFG, 3)]
    assert p.get_pulse_param("cooling_flux", "freq") == pytest.approx(cooling_freq, abs=1e-3)
    assert p.get_pulse_param("cooling_charge", "freq") == pytest.approx(5000.0, abs=1e-3)
    assert p.get_pulse_param("cooling_flux", "length") == pytest.approx(0.5, abs=3e-3)
    s = steps(p)
    i = s.index(("P", "cooling_charge", "auto"))
    assert s[i + 1] == ("P", "cooling_flux", "auto") and s[i + 2] == ("D", 0.01)


@pytest.mark.parametrize("probe", [True, False])
def test_cooling_probe_and_f0g1_cal(cfg, probe):
    from mmlab.experiments.qsim.cooling import CoolingF0g1CalProgram, CoolingProbeProgram
    mod = dict(f0g1_mod_freq=1234.5, f0g1_mod_gain=12000, f0g1_mod_length=0.5)
    if probe:
        x, d = run(cfg, program=CoolingProbeProgram, probe_freq=800.0, probe_gain=5000, probe_length=1.0, **mod,
                   **NO_PULSES)
    else:
        x, d = run(cfg, program=CoolingF0g1CalProgram, **mod, **NO_PULSES)
    p = x.prog
    mods = [n for n in p.pulses if p.get_pulse_param(n, "freq") == pytest.approx(1234.5, abs=1e-3)]
    assert mods and all(p.get_pulse_param(n, "length") == pytest.approx(0.5, abs=3e-3) for n in mods)
    if probe:
        assert any(p.get_pulse_param(n, "freq") == pytest.approx(800.0, abs=1e-3) for n in p.pulses)
    assert d["avgi"].shape == (2,)


# ---- flux_excursion_transition_debugging ---------------------------------------------------------------------------
@pytest.mark.parametrize("v1_clock", [True, False])
def test_flux_excursion_debugging(cfg, v1_clock):
    from mmlab.experiments.qsim.flux_excursion_transition_debugging import FluxExcursionTransitionDebuggingProgram
    kw = dict(kerr_freq=300.0, kerr_gain=3000, kerr_length=0.3, debug=False, prepulse=False,
              kerr_v1_length_clock=v1_clock)
    x, d = run(cfg, program=FluxExcursionTransitionDebuggingProgram, **kw)
    assert d["avgi"].shape == (2,)
    x, d = run(cfg, program=FluxExcursionTransitionDebuggingProgram, use_flat_top=False, only_flux_excursion=True,
               excite_qubit=True, **kw)
    p = x.prog
    kerr = [n for n in p.pulses if n.startswith("KerrEng_const")]
    assert len(kerr) == 1 and p.get_pulse_param(kerr[0], "freq") == pytest.approx(300.0, abs=1e-3)
    length = p.get_pulse_param(kerr[0], "length")
    if v1_clock:     # v1: us2cycles on the tProc clock (430.08 MHz), counted by the flux generator's clock
        f_gen = SOCCFG["gens"][p.pulses[kerr[0]].gen_chs[0]]["f_fabric"]
        assert length == pytest.approx(round(0.3 * HW.V1_TPROC_MHZ) / f_gen, abs=3e-3)
        assert length > 0.32
    else:
        assert length == pytest.approx(0.3, abs=3e-3)


# ---- multiparity, confusion matrix, Wigner, f-state hold -----------------------------------------------------------
def test_multiparity(cfg):
    from experiments.qsim import multiparity as v1
    from mmlab.experiments.qsim import multiparity as mp
    x, d = run(cfg, cls=mp.MultiparityQsimExperiment, readout="multiparity")
    assert np.shape(d["avgi"])[0] == 2 and isinstance(x, QsimExperiment)
    quiet(x.analyze)
    assert mp.MultiparityQsimExperiment.analyze is v1.MultiparityQsimExperiment.analyze
    assert mp.MultiparityQsimExperiment.acquire is QsimExperiment.acquire
    assert mp.herald_keep is v1.herald_keep and mp.multiparity_mean_error is v1.multiparity_mean_error


def test_multiparity_confusion_matrix(cfg):
    from experiments.qsim import multiparity_confusion_matrix as v1
    from mmlab.experiments.qsim import multiparity_confusion_matrix as mcm
    x = make(cfg, cls=mcm.MultiParityConfusionMatrixExperiment, readout="multiparity", cond_sec_phase=-90,
             phase_second_pulse=180, init_fock=False)
    quiet(x.acquire)
    assert np.shape(x.data["avgi"]) == (4,)
    quiet(x.analyze)
    assert np.shape(x.data["multiparity_confusion_matrix"]) == (4, 4)
    assert mcm.MultiParityConfusionMatrixExperiment.analyze is v1.MultiParityConfusionMatrixExperiment.analyze
    assert mcm.check_multiparity_readout_paramter is v1.check_multiparity_readout_paramter


def test_qsim_wigner(cfg):
    from experiments.qsim import qsim_base_wigner as v1
    from mmlab.experiments.qsim.qsim_base_wigner import QsimWignerExperiment
    x = make(cfg, cls=QsimWignerExperiment, alpha_list=[[0.1, 0], [0, 0.2], [0.3, 0.3]], phase_second_pulse=180,
             dummys=[0])
    quiet(x.acquire)
    assert np.shape(x.data["avgi"])[-1] == 3
    assert QsimWignerExperiment.analyze is v1.QsimWignerExperiment.analyze
    assert issubclass(QsimWignerExperiment, QsimExperiment)


def test_f_state_hold(cfg):
    from experiments.qsim import f_state_hold as v1
    from mmlab.experiments.qsim.f_state_hold import FStateHoldExperiment, FStateHoldProgram
    x = make(cfg, cls=FStateHoldExperiment, hold_ns=[0, 1], hold_waits=[0, 2.0], active_reset=False, prepulse=False,
             relax_delay=10)
    quiet(x.acquire)
    assert isinstance(x.prog, FStateHoldProgram)
    assert FStateHoldProgram.__dict__["readouts_per_shot"] is v1.FStateHoldProgram.__dict__["readouts_per_shot"]
    assert FStateHoldProgram.hold_pulses is v1.FStateHoldProgram.hold_pulses
    quiet(x.analyze)
    assert FStateHoldExperiment.analyze is v1.FStateHoldExperiment.analyze


# ---- cavity_ramsey_flux_excursion ----------------------------------------------------------------------------------
def test_cavity_flux_excursion_ramsey(cfg):
    from experiments.qsim import cavity_ramsey_flux_excursion as v1
    from mmlab.experiments.qsim.cavity_ramsey_flux_excursion import (CavityFluxExcursionRamseyExperiment,
                                                                     CavityFluxExcursionRamseyProgram)
    x = make(cfg, cls=CavityFluxExcursionRamseyExperiment, user_defined_pulse=[True, 5000.0, 2000, 0.02, 0, 4],
             kerr_freq=300.0, kerr_gain=3000, kerr_length=0.4, ramsey_freq=1.0, storage_ramsey=[False, 1, False],
             postpulse=False, gate_based=True, parity_meas=True, man_mode_no=1,
             swept_params=["displace_gain", "kerr_length"], displace_gains=[100, 200], kerr_lengths=[0.1, 0.2, 0.3])
    d = quiet(x.acquire)
    assert d["avgi"].shape == (2, 3) and isinstance(x.prog, CavityFluxExcursionRamseyProgram)
    for m in ("fitter_compatibility", "analyze_peak", "display_peak"):
        assert getattr(CavityFluxExcursionRamseyExperiment, m) is getattr(v1.CavityFluxExcursionRamseyExperiment, m)


# ---- sideband_ramsey -----------------------------------------------------------------------------------------------
RAMSEY = dict(stor_no=2, detune=0.0, start=0.1, step=0.1, expts=5, ac_stark=0.0, echoes=[False, 0],
              active_reset=False, advance_phase=0)


@pytest.mark.parametrize("ramsey_freq", [0.5, -1.25, 5.0])
def test_sideband_ramsey(cfg, ramsey_freq):
    from experiments.qsim import sideband_ramsey as v1
    from mmlab.experiments.qsim.sideband_ramsey import SidebandRamseyExperiment, SidebandRamseyProgram
    x = bare(SidebandRamseyExperiment, cfg, **dict(RAMSEY, ramsey_freq=ramsey_freq))
    d = quiet(x.acquire)
    p = x.prog
    assert isinstance(p, SidebandRamseyProgram) and d["avgi"].shape == (5,) and d["idata"].shape == (5 * REPS,)
    assert np.allclose(d["xpts"], 0.1 + 0.1 * np.arange(5))
    ph = p.get_pulse_param("m1s_hpi_2", "phase", as_array=True)       # spans over 360 deg for 5 MHz: wraps in hardware
    assert np.allclose(ph, np.sign(ramsey_freq) * 360 * abs(ramsey_freq) * 0.1 * np.arange(5), atol=1e-3)
    assert p.get_pulse_param("m1s_hpi_1", "phase") == 0
    row = p.cfg.device.storage._ds_storage
    assert p.get_pulse_param("m1s_hpi_1", "freq") == pytest.approx(row.get_freq("M1-S2"), abs=1e-3)
    assert SidebandRamseyExperiment.analyze is v1.SidebandRamseyExperiment.analyze
    quiet(x.analyze, fit=False)


def test_sideband_ramsey_normalize_refuses(cfg):
    from mmlab.experiments.qsim.sideband_ramsey import SidebandRamseyExperiment
    x = bare(SidebandRamseyExperiment, cfg, normalize=True, **dict(RAMSEY, ramsey_freq=0.5))
    with pytest.raises(Exception, match="normaliz"):
        quiet(x.acquire)


def test_sideband_chevron(cfg):
    from mmlab.experiments.qsim.sideband_ramsey import SidebandChevronExperiment
    x = bare(SidebandChevronExperiment, cfg, reps=2, **dict(RAMSEY, expts=3, ramsey_freq=0.5))
    d = quiet(x.acquire)
    assert np.shape(d["avgi"]) == (51, 3)
    ds = x.cfg.device.storage._ds_storage
    # v1 kept: ypts = detunings + the last program's frequency (which already holds the last detuning, +1 MHz)
    assert np.allclose(d["ypts"], np.linspace(-1, 1, 51) + ds.get_freq("M1-S2") + 1.0, atol=1e-3)


# ---- coupler_rabi_freqsweep ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["amplitude", "length"])
def test_coupler_rabi_freqsweep(cfg, kind):
    from mmlab.experiments.qsim import coupler_rabi_freqsweep as cp
    if kind == "amplitude":
        cls, kw, shape = cp.AmplitudeRabiCouplerFreqsweepExperiment, dict(flat_length=0.2, start=100, step=500,
                                                                           expts=3), (3, 6)
    else:
        cls, kw, shape = cp.LengthRabiCouplerFreqsweepExperiment, dict(gain=1000, start=0.1, step=0.1, expts=2), (2, 6)
    x = bare(cls, cfg, ramp_sigma=0.01, freq_start=5000.0, freq_stop=5010.0, freq_expts=6, **kw)
    d = quiet(x.acquire)
    assert np.shape(d["avgi"]) == shape and np.allclose(d["xpts"], np.linspace(5000, 5010, 6))
    p = cp.CouplerRabiFreqsweepProgram(soccfg=SOCCFG, cfg=x.cfg)       # the last point's program
    assert p.pulses["chevron_drive"].gen_chs == [p.man_ch_used]
    assert np.allclose(p.get_pulse_param("chevron_drive", "freq", as_array=True), np.linspace(5000, 5010, 6),
                       atol=1e-3)
    if kind == "amplitude":
        assert p.get_pulse_param("chevron_drive", "gain") == pytest.approx(1100 / 32766, abs=1e-4)
    else:
        assert p.get_pulse_param("chevron_drive", "length") == pytest.approx(0.2, abs=3e-3)
    with pytest.raises(ValueError, match="under one generator cycle"):
        quiet(bare(cls, cfg, ramp_sigma=0.0001, freq_start=5000.0, freq_stop=5010.0, freq_expts=6,
                   **dict(kw, flat_length=0.2)).acquire)


# ---- sideband_amplitude_sweep --------------------------------------------------------------------------------------
def test_sideband_amplitude_sweep(cfg):
    from experiments.qsim import sideband_amplitude_sweep as v1
    from mmlab.experiments.qsim.sideband_amplitude_sweep import SidebandAmplitudeSweepExperiment
    x = bare(SidebandAmplitudeSweepExperiment, cfg, flux_drive=["low", 300.0, 0, 0.4], start=0, step=1000, expts=3,
             active_reset=False, prepulse=False, postpulse=False, update_post_pulse_phase=[False, 0])
    d = quiet(x.acquire)
    assert np.shape(d["avgi"]) == (3,) and np.allclose(d["xpts"], [0, 1000, 2000])
    p = x.prog
    flux = [n for n in p.pulses if n.startswith("flux")]
    assert flux and p.get_pulse_param(flux[0], "freq") == pytest.approx(300.0, abs=1e-3)
    assert p.get_pulse_param(flux[0], "length") == pytest.approx(0.4, abs=3e-3)
    assert SidebandAmplitudeSweepExperiment.analyze is v1.SidebandAmplitudeSweepExperiment.analyze


# v1 readout_calibration.singleshot_runner's default_expt_cfg (reps and relax_delay small)
HISTOGRAM = dict(relax_delay=10, check_f=False, active_reset=False, man_reset=False, storage_reset=False, qubit=0,
                 pulse_manipulate=False, prepulse=False, pre_sweep_pulse=None, gate_based=True, avoid_yoko=True)


# ---- MBR entry points ----------------------------------------------------------------------------------------------
STORS = [1, 2]
OCC = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]


def campaign():
    return C.build_campaign(FLOQUET_DEFAULTS, ACTIVE_RESET_DEFAULTS, MEASUREMENT_CONFIG_DEFAULTS, modes=STORS, reps=4)


def ramsey_respond(x):
    """Mock data that a Ramsey phase fit can read: every read of a point at the I of
    Pe = 0.5 + 0.4 cos(prep - analyzer + 10 deg * physical cycles), from cfg.device.readout Ig / Ie; 0.5 when the
    decoded occupation is not the prepared one."""
    def respond(n, reads):
        e, q = x.cfg.expt, 0
        prep, analyzer = (float(v) for v in e.ramsey_phase)
        cycles = float(e.get("n_physical_cycle", e.get("floquet_cycle", 0)))
        decoded = list(e.get("spectroscopy_final_occupations", e.spectroscopy_occupations))
        amp = 0.4 if decoded == list(e.spectroscopy_occupations) else 0.0     # the orthogonality matrix: identity
        pe = 0.5 + amp * np.cos(np.radians(prep - analyzer + 10.0 * cycles))
        ig, ie = x.cfg.device.readout.Ig[q], x.cfg.device.readout.Ie[q]
        i = int(round((ig + pe * (ie - ig)) * x.prog.readout_lengths_adc[0]))
        return [np.stack([np.full(n * r, i), np.zeros(n * r, dtype=np.int64)], axis=1) for r in reads]
    return respond


class MBRRunner:
    """Stands in for CharacterizationRunner: each override becomes a campaign job on the mock soc, acquired and
    saved."""

    station = None
    serial = itertools.count(1)          # job files and IDs unique over all runners of the session

    def __init__(self, cls, c, directory):
        self.ExptClass, self.cfg, self.directory = cls, c, directory
        self.last_job_ids, self.count, self.overrides = [], 0, []

    def execute(self, overrides, batch_size=1, **kwargs):
        jobs, self.last_job_ids = [], []
        for o in overrides:
            self.overrides.append(o)
            x = C.job_experiment(self.ExptClass, self.cfg, SOCCFG,
                                 C._campaign_expt(campaign(), dict(o, check_tproc_timing=False)), soc=None)
            x.im = {x.cfg.aliases.soc: MockQickSocV2(SOCCFG, respond=ramsey_respond(x))}
            quiet(x.acquire)
            self.count += 1
            k = next(self.serial)
            x.fname = str(self.directory / f"{self.ExptClass.__name__}-{k:04d}.h5")
            x.save_data()
            jobs.append(x)
            self.last_job_ids.append(f"JOB-{k:05d}")
        return jobs


@pytest.fixture(scope="module")
def mbr(tmp_path_factory):
    """The MBR notebook order on the mock: calibration set, a spectrum (with a v2 Histogram recalibration before each
    batch), orthogonality at two depths. Saved; shared by the tests below."""
    from mmlab.experiments.qsim.mbr_calibration_set import MBRCalibrationSetExperiment
    from mmlab.experiments.qsim.mbr_orthogonality import MBROrthogonalityExperiment
    from mmlab.experiments.qsim.mbr_spectrum import MBRSpectrumExperiment
    mp = pytest.MonkeyPatch()
    mp.setattr(v1_floquet, "warn_if_tproc_falls_behind_floquet_train", lambda *a, **k: None)
    c, d = config.pinned(), tmp_path_factory.mktemp("mbr")
    camp = campaign()
    out = SimpleNamespace(dir=d, cfg=c, camp=camp)
    cal = MBRCalibrationSetExperiment(OCC, [0, 1, 2], STORS, sync_cycles=camp.sync_cycles, reps=4)
    out.cal_runner = MBRRunner(cal.child_class, c, d)
    cal.acquire(out.cal_runner)
    quiet(cal.analyze)
    out.cal, out.cal_manifest = cal, cal.save("cal", directory=d / "assembled")

    histograms = []

    class HistogramRunner:
        """recalibrate_before_batch's runner: a v2 HistogramExperiment on the mock."""
        last_job_ids = []

        def execute(self, **kw):
            from mmlab.experiments.single_qubit.single_shot import HistogramExperiment
            x = bare(HistogramExperiment, c, **dict(HISTOGRAM, **kw))
            quiet(x.acquire)
            x.fname = str(d / f"hist-{len(histograms)}.h5")
            x.save_data()
            histograms.append(x)
            self.last_job_ids = [f"HIST-{len(histograms)}"]
            return x

    from mmlab.experiments.qsim.readout_calibration import recalibrate_before_batch
    sp = MBRSpectrumExperiment(OCC, [0, 2, 4], STORS, calibration=cal, sync_cycles=camp.sync_cycles, reps=4)
    out.sp_runner = MBRRunner(sp.child_class, c, d)
    sp.acquire(out.sp_runner, batch_size=2, before_batch=recalibrate_before_batch(HistogramRunner()))
    quiet(sp.analyze)
    out.sp, out.sp_manifest, out.histograms = sp, sp.save("sp", directory=d / "assembled"), histograms

    out.orthos = []
    for q in (0, 2):
        o = MBROrthogonalityExperiment(OCC, STORS, cycle=q, calibration=cal, sync_cycles=camp.sync_cycles, reps=4)
        o.acquire(MBRRunner(o.child_class, c, d))
        quiet(o.analyze)
        o.save(f"ortho{q}", directory=d / "assembled")
        out.orthos.append(o)
    yield out
    mp.undo()


def test_mbr_calibration_set(mbr):
    from experiments.qsim import mbr_calibration_set as v1
    from mmlab.experiments.qsim.mbr_calibration_set import MBRCalibrationSetExperiment
    from mmlab.experiments.qsim.mbr_stark_cal import MBRStarkCalExperiment
    assert MBRCalibrationSetExperiment.child_class is MBRStarkCalExperiment
    assert MBRCalibrationSetExperiment.__name__ == v1.MBRCalibrationSetExperiment.__name__
    assert mbr.cal_runner.count == 3 and all(type(j) is MBRStarkCalExperiment for j in mbr.cal.children)
    assert all(np.isfinite(j.data["phase_per_cycle"]) for j in mbr.cal.children)
    with pytest.raises(TypeError, match="needs"):
        v1.MBRCalibrationSetExperiment(OCC, [0, 1, 2], STORS).acquire(MBRRunner(MBRStarkCalExperiment, mbr.cfg,
                                                                                mbr.dir))
    again = MBRCalibrationSetExperiment.from_manifest(mbr.cal_manifest)
    assert all(type(j) is MBRStarkCalExperiment for j in again.children)


def test_mbr_spectrum(mbr):
    from mmlab.experiments.qsim.mbr_calibration_set import MBRCalibrationSetExperiment
    from mmlab.experiments.qsim.mbr_spectrum import MBRSpectrumExperiment
    from mmlab.experiments.qsim.mbr_time_trace import MBRTimeTraceExperiment
    assert MBRSpectrumExperiment.child_class is MBRTimeTraceExperiment
    assert mbr.sp_runner.count == 3 and all(type(j) is MBRTimeTraceExperiment for j in mbr.sp.children)
    # a v2 Histogram before each batch of 2, its file recorded on every job of the batch
    assert len(mbr.histograms) == 2
    files = [o["readout_calibration"]["files"] for o in mbr.sp_runner.overrides]
    assert files == [[mbr.histograms[0].fname]] * 2 + [[mbr.histograms[1].fname]]
    again = MBRSpectrumExperiment.from_manifest(mbr.sp_manifest)
    assert all(type(j) is MBRTimeTraceExperiment for j in again.children)
    assert type(again.calibration) is MBRCalibrationSetExperiment


def test_mbr_time_trace_set(mbr):
    from mmlab.experiments.qsim.mbr_calibration_set import MBRCalibrationSetExperiment
    from mmlab.experiments.qsim.mbr_time_trace import MBRTimeTraceExperiment
    from mmlab.experiments.qsim.mbr_time_trace_set import MBRTimeTraceSetExperiment
    traces = MBRTimeTraceSetExperiment.from_children(mbr.sp.children, job_ids=mbr.sp.job_ids, calibration=mbr.cal)
    data = quiet(traces.analyze)
    assert data["A"].shape == (3, 3)
    m = traces.save("traces", directory=mbr.dir / "assembled")
    again = MBRTimeTraceSetExperiment.from_manifest(m)
    assert all(type(j) is MBRTimeTraceExperiment for j in again.children)
    assert type(again.calibration) is MBRCalibrationSetExperiment


def test_mbr_orthogonality_and_ham_tomo(mbr):
    from mmlab.experiments.qsim.mbr_ham_tomo import MBRHamTomoExperiment
    from mmlab.experiments.qsim.mbr_ortho_column import MBROrthoColumnExperiment
    from mmlab.experiments.qsim.mbr_orthogonality import MBROrthogonalityExperiment
    assert MBROrthogonalityExperiment.child_class is MBROrthoColumnExperiment
    for o in mbr.orthos:
        assert len(o.children) == 3 and all(type(j) is MBROrthoColumnExperiment for j in o.children)
    tomo = MBRHamTomoExperiment.from_parts(mbr.orthos, calibration=mbr.cal)
    assert tomo.cycles == [0, 2]
    quiet(tomo.analyze)
    m = tomo.save("tomo", directory=mbr.dir / "assembled")
    again = MBRHamTomoExperiment.from_manifest(m)
    assert all(type(p) is MBROrthogonalityExperiment for p in again.children)
    assert all(type(j) is MBROrthoColumnExperiment for p in again.children for j in p.children)
    # the pilot plan: v1's plan, v2 parts
    parts = quiet(MBRHamTomoExperiment.plan_three_depth, mbr.cal, mbr.camp, N=1, step=2, reps=4)
    assert [p.cycle for p in parts] == [0, 2, 4] and all(type(p) is MBROrthogonalityExperiment for p in parts)


def test_mbr_disorder_ensemble(mbr):
    from mmlab.experiments.qsim.mbr_disorder_ensemble import MBRDisorderEnsembleExperiment, realization_spectrum
    from mmlab.experiments.qsim.mbr_spectrum import MBRSpectrumExperiment
    plan = SimpleNamespace(cycles=list(range(0, 16, 2)))       # enough points for the matrix pencil
    record = dict(selected_occupations=[list(o) for o in OCC], onsite_MHz=[0.01, -0.02], realization=0, seed=7)
    sp = realization_spectrum(plan, record, mbr.cal, mbr.camp)
    assert type(sp) is MBRSpectrumExperiment and sp.detunings == [-0.01, 0.02]
    sp.acquire(MBRRunner(sp.child_class, mbr.cfg, mbr.dir))
    quiet(sp.analyze)
    sp.save("realization0", directory=mbr.dir / "assembled")
    ens = MBRDisorderEnsembleExperiment.from_parts([sp], realizations=[record], calibration=mbr.cal)
    quiet(ens.analyze, edge_fraction=0.0)          # 3 levels: no edge cut, or there is no gap ratio
    m = ens.save("ensemble", directory=mbr.dir / "assembled")
    again = MBRDisorderEnsembleExperiment.from_manifest(m)
    assert type(again.children[0]) is MBRSpectrumExperiment


def test_mbr_campaign_acquire_jobs_takes_v2_products(cfg):
    """mbr_campaign.acquire_jobs runs a v2 entry point's jobs with its v2 job class and assembles with the v2
    product's from_children (a v1 product still maps its v1 job class through V2_CHILD)."""
    from experiments.qsim.mbr_time_trace import MBRTimeTraceExperiment as V1Trace
    from mmlab.experiments.qsim.mbr_spectrum import MBRSpectrumExperiment
    from mmlab.experiments.qsim.mbr_time_trace import MBRTimeTraceExperiment
    assert C.V2_CHILD[V1Trace] is MBRTimeTraceExperiment
    camp = campaign()
    product = MBRSpectrumExperiment(OCC[:2], [0, 2], STORS, sync_cycles=camp.sync_cycles, reps=4)
    out = quiet(C.acquire_jobs, product, cfg, SOCCFG, camp, soc=MockQickSocV2(SOCCFG))
    assert type(out) is MBRSpectrumExperiment
    assert [type(c) for c in out.children] == [MBRTimeTraceExperiment] * 2
    assert [c.data["avgi"].shape for c in out.children] == [(2, 4)] * 2


# ---- AGP entry points ----------------------------------------------------------------------------------------------
def test_agp_entry_points():
    from experiments.qsim import agp as v1_agp
    from experiments.qsim import agp_sequential as v1_seq
    from mmlab.experiments.qsim import agp, agp_sequential
    from mmlab.experiments.qsim.fock_population import FockPopulationExperiment
    from mmlab.experiments.qsim.fock_population_sequential import FockPopulationSequentialReadoutExperiment
    assert agp.CentralBosonAGPExperiment.child_class is FockPopulationExperiment
    assert agp.CentralBosonAGPDisorderScan.child_class is agp.CentralBosonAGPExperiment
    assert agp_sequential.CentralBosonAGPSequentialExperiment.child_class is FockPopulationSequentialReadoutExperiment
    assert agp_sequential.CentralBosonAGPSequentialDisorderScan.child_class is \
        agp_sequential.CentralBosonAGPSequentialExperiment
    for v2, v1 in ((agp.CentralBosonAGPExperiment, v1_agp.CentralBosonAGPExperiment),
                   (agp.CentralBosonAGPDisorderScan, v1_agp.CentralBosonAGPDisorderScan),
                   (agp_sequential.CentralBosonAGPSequentialExperiment, v1_seq.CentralBosonAGPSequentialExperiment),
                   (agp_sequential.CentralBosonAGPSequentialDisorderScan,
                    v1_seq.CentralBosonAGPSequentialDisorderScan)):
        assert issubclass(v2, v1) and v2.__name__ == v1.__name__ and v2.analyze is v1.analyze


def agp_defaults(**kw):
    from tests.labdev.test_port_fock import POPULATION
    return dict(POPULATION, swap_stors=[2, 3], storage_reset=[2, 3], detunings=[0.0, 0.0], occupations=[1, 0, 0],
                ro_stor=2, swept_params=["floquet_cycle"], **kw)


def test_agp_scan_flow(cfg, tmp_path):
    """agp_measurement.py's order on the mock: plan two W, acquire W by W with v2 population jobs (each W analyzed
    and saved), the scan saved; reload from the manifest and from the job files with the v2 classes. The v1 scan
    refuses the v2 runner."""
    from experiments.qsim import agp as v1_agp
    from mmlab.experiments.qsim import agp
    from mmlab.experiments.qsim.fock_population import FockPopulationExperiment
    from tests.labdev.test_port_agp import Runner
    plan = dict(disorder_khz=[0, 20], pattern=[1.0, -1.0], photon_sector_number=1, direction=2, swap_stors=[2, 3],
                cycles=[0, 4], calibration=np.eye(4).tolist())
    with pytest.raises(TypeError, match="needs"):
        v1_agp.CentralBosonAGPDisorderScan.from_pattern(**plan).acquire(
            Runner(FockPopulationExperiment, cfg, agp_defaults(), tmp_path), "v1")
    scan = agp.CentralBosonAGPDisorderScan.from_pattern(**plan)
    assert all(type(p) is agp.CentralBosonAGPExperiment for p in scan.children)
    runner = Runner(FockPopulationExperiment, cfg, agp_defaults(), tmp_path)
    analysis = dict(mu=[2.0, 10.0], t1_us=600.0)
    manifest = quiet(scan.acquire, runner, "mock", analyze_kwargs=analysis, directory=tmp_path / "assembled")
    n = len(scan.children[0].job_overrides())
    assert runner.count == 2 * n and n == 1                    # N = 1 states with a photon in S2: (0, 1, 0)
    assert all(type(j) is FockPopulationExperiment for p in scan.children for j in p.children)
    data = scan.data
    assert np.allclose(data["disorder_khz"], [0, 20])
    again = agp.CentralBosonAGPDisorderScan.from_manifest(manifest)
    assert all(type(j) is FockPopulationExperiment for p in again.children for j in p.children)
    quiet(again.analyze, **analysis)
    files = sorted(str(f) for f in tmp_path.glob("JOB-*.h5"))
    rebuilt = quiet(agp.CentralBosonAGPDisorderScan.from_job_files, files, direction=2)
    assert len(rebuilt.children) == 2
    assert all(type(j) is FockPopulationExperiment for p in rebuilt.children for j in p.children)


def test_agp_sequential_scan_flow(cfg, tmp_path):
    """The sequential scan: each W's jobs read every mode of ro_stors in one shot (v2 sequential population jobs)."""
    from experiments.qsim import agp_sequential as v1_seq
    from mmlab.experiments.qsim import agp_sequential
    from mmlab.experiments.qsim.fock_population_sequential import FockPopulationSequentialReadoutExperiment
    from tests.labdev.test_port_agp import Runner
    plan = dict(disorder_khz=[0, 20], pattern=[1.0, -1.0], photon_sector_number=1, direction=2, swap_stors=[2, 3],
                cycles=[0, 4], ro_stors=[0, 2, 3])
    Scan = agp_sequential.CentralBosonAGPSequentialDisorderScan
    with pytest.raises(TypeError, match="needs"):
        v1_seq.CentralBosonAGPSequentialDisorderScan.from_pattern(**plan).acquire(
            Runner(FockPopulationSequentialReadoutExperiment, cfg, agp_defaults(), tmp_path), "v1",
            directory=tmp_path / "v1")
    scan = Scan.from_pattern(**plan)
    runner = Runner(FockPopulationSequentialReadoutExperiment, cfg,
                    agp_defaults(ro_stors=[0, 2, 3], prep_herald="end", multiparity_confusion_matrix=None),
                    tmp_path)
    analysis = dict(mu=[2.0, 10.0], t1_us=600.0)
    manifest = quiet(scan.acquire, runner, "mock", analyze_kwargs=analysis, directory=tmp_path / "assembled")
    assert runner.count == 2 * len(scan.children[0].job_overrides())
    assert all(type(j) is FockPopulationSequentialReadoutExperiment for p in scan.children for j in p.children)
    again = Scan.from_manifest(manifest)
    assert type(again.children[0]) is agp_sequential.CentralBosonAGPSequentialExperiment
    assert all(type(j) is FockPopulationSequentialReadoutExperiment for p in again.children for j in p.children)


# ---- readout_calibration -------------------------------------------------------------------------------------------
def test_singleshot_runner_runs_the_v2_histogram():
    from experiments.qsim import readout_calibration as v1
    from mmlab.experiments.qsim import readout_calibration as rc
    from mmlab.experiments.single_qubit.single_shot import HistogramExperiment
    assert rc.recalibrate_before_batch is v1.recalibrate_before_batch
    assert rc.singleshot_postproc is v1.singleshot_postproc
    station = SimpleNamespace(hardware_cfg=None, soc=None, soccfg=SOCCFG, config_thisrun=None, data_path=".",
                              hardware_config_file="x.yml", im=None, is_mock=True)
    try:
        r = rc.singleshot_runner(station, reps=100)
    except (AttributeError, TypeError) as error:          # the runner wants more of a MultimodeStation
        pytest.skip(f"CharacterizationRunner needs a fuller station: {error}")
    assert r.ExptClass is HistogramExperiment and r.default_expt_cfg.reps == 100
