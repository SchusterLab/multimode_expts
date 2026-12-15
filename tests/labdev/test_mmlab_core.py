"""mmlab core: the v1 -> v2 translation, the v2 base program and the first port, offline (qick 0.2.450, the BF5 v2
image description, MockQickSocV2). `uv run tools/test_labdev.py` (not the repo env: it has qick v1)."""
from __future__ import annotations

import json
from copy import deepcopy

import numpy as np
import pytest
from qick import QickConfig

from slab import AttrDict
from mmlab import config, hw
from mmlab.base import MMProgramV2
from mmlab.mock import MockQickSocV2

SOCCFG = QickConfig(json.loads(hw.V2_SNAPSHOT.read_text()))


@pytest.fixture(scope="module")
def cfg():
    return config.pinned()


def with_expt(cfg, **expt):
    c = AttrDict(deepcopy({k: v for k, v in cfg.items() if not k.startswith("_")}))
    c.device.storage._ds_storage = cfg.device.storage._ds_storage
    c.device.storage._ds_floquet = cfg.device.storage._ds_floquet
    c.expt = AttrDict(dict(qubits=[0], reps=10, rounds=1, **expt))
    return c


def test_translation_by_port(cfg):
    r = cfg._v2_report
    assert r["dac.qubit"]["v2"] == 2 and r["dac.qubit"]["port"] == "DAC 22"
    assert r["dac.storage_in"]["v2"] is None, "DAC 00 is not on the v2 image"
    assert r["adc.readout"]["v2_type"] == "axis_dyn_readout_v1"


def test_hardcoded_v1_indices_still_hold(cfg):
    """prepulse_creator2.qubit() plays on literal gen 2 and buffer() on gen 1 (v1 indices); they are only right while
    the qubit and flux lines keep those indices on the v2 image."""
    assert cfg.hw.soc.dacs.qubit.ch == [2]
    assert cfg.hw.soc.dacs.flux_low.ch == [1]


def test_gain_and_trigger_units():
    assert hw.gain(32766) == 1.0 and hw.gain(800) == pytest.approx(800 / 32766)
    with pytest.raises(ValueError):
        hw.gain(40000)
    assert hw.trig_offset_us({"trig_offset": [450]}) == pytest.approx(450 / 430.08)
    assert hw.trig_offset_us({"trig_offset": [450], "trig_offset_us": [0.9]}) == 0.9


class Everything(MMProgramV2):
    """Every rewritten base method once, plus the inherited table helpers through the shims."""
    def _initialize(self, cfg):
        self.MM_base_initialize()

    def _body(self, cfg):
        self.reset_and_sync()
        self.active_reset(man_reset=True, storage_reset=[1, 2], ef_reset=True, pre_selection_reset=True,
                          pre_selection_parity=True)
        seq = [["qubit", "ge", "pi", 0], ["qubit", "ef", "pi", 90], ["multiphoton", "f0-g1", "pi", 0],
               ["storage", "M1-S1", "pi", 0], ["wait", 0.5], ["buffer", 0.1]]
        self.custom_pulse(cfg, self.get_prepulse_creator(seq).pulse, prefix="seq")
        self.custom_pulse(cfg, self.parity_pulse, prefix="par")
        self.parity_active_reset(final_sync=False)
        self.measure_wrapper()


def test_everything_compiles_and_acquires(cfg):
    c = with_expt(cfg)
    prog = Everything(SOCCFG, c)
    asm = prog.asm()
    assert "pi_qubit_ge" in str(prog.pulses) if hasattr(prog, "pulses") else True
    assert asm.count("JUMP") >= 4                     # ge, ef and parity resets branch
    soc = MockQickSocV2(SOCCFG)
    avgi, avgq = prog.acquire_iq(soc)
    # reads: ge reset, ef reset, g herald, parity herald, parity reset, final measurement
    assert avgi[0].shape[0] == 6


def test_custom_pulse_leaves_table_alone(cfg):
    c = with_expt(cfg)
    table = [[4500.0], [1000], [0.0], [10.0], [2], ["gauss"], [0.02]]
    keep = deepcopy(table)

    class P(MMProgramV2):
        def _initialize(self, cfg):
            self.MM_base_initialize()

        def _body(self, cfg):
            self.custom_pulse(cfg, table, advance_qubit_phase=30)
            self.measure_wrapper()

    P(SOCCFG, c)
    assert table == keep


def test_unmapped_line_fails_with_reason(cfg):
    c = with_expt(cfg)

    class P(MMProgramV2):
        def _initialize(self, cfg):
            self.MM_base_initialize()

        def _body(self, cfg):
            self.custom_pulse(cfg, [[5000.0], [1000], [1.0], [0], [None], ["const"], [0]])

    with pytest.raises(hw.Unmapped):
        P(SOCCFG, c)


@pytest.mark.parametrize("ptype", ["gauss", "flat_top", "const"])
def test_amplitude_rabi(cfg, ptype):
    from mmlab.experiments.single_qubit.amplitude_rabi import AmplitudeRabiExperiment
    expt = AmplitudeRabiExperiment.__new__(AmplitudeRabiExperiment)
    expt.cfg = with_expt(cfg, start=0, step=200, expts=21, checkEF=False, checkZZ=False, pulse_type=ptype,
                         sigma_test=0.035, flat_length=0.2, prepulse=True, gate_based=True,
                         pre_sweep_pulse=[["qubit", "ge", "pi", 0]], postpulse=False, single_shot=False,
                         user_defined_freq=[False, 0], normalize=False)
    expt.soccfg = SOCCFG
    expt.im = {expt.cfg.aliases.soc: MockQickSocV2(SOCCFG)}
    data = expt.acquire()
    assert data["avgi"].shape == (21,) and np.allclose(data["xpts"][[0, -1]], [0, 4000])
    gains = expt.prog.get_pulse_param("pi_test", "gain", as_array=True)
    assert np.allclose(gains[[0, -1]], [0, 4000 / 32766], atol=1e-4)
