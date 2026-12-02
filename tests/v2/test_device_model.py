"""The typed device model: V1 conversion, fail-loud validation, updates with provenance."""

import pytest
from pydantic import ValidationError

from multimode.device import CalUpdate, DeviceModel


def test_v1_conversion_gives_scalars_and_one_f0g1(model):
    q = model.calib.qubit
    assert isinstance(q.f_ge_mhz, float) and isinstance(q.pulses["pi_ge"].gain, int)
    assert model.calib.ladder.fg[0].pi.freq_mhz == pytest.approx(1989.6777, abs=1e-3)
    assert "M1" not in model.calib.swaps  # the retired f0-g1 store is not carried
    assert any("retired f0-g1" in s for s in model.source["not_converted"])


def test_placeholders_are_dropped_not_carried(model):
    assert all(r.hpi is None for r in model.calib.ladder.ef)  # V1 en-fn hpi rows are frequency 0
    assert all(s.freq_mhz > 0 for s in model.calib.swaps.values())  # the -1 rows


def test_trig_offset_is_converted_from_v1_cycles(model):
    assert model.calib.readout.trig_offset_us == pytest.approx(500 / 430.08)


def test_a_misspelled_key_fails_at_load(model):
    raw = model.model_dump()
    raw["calib"]["readout"]["treshold"] = 1.0
    with pytest.raises(ValidationError, match="treshold"):
        DeviceModel.model_validate(raw)


def test_yaml_round_trip(model):
    assert DeviceModel.from_yaml(model.to_yaml()) == model


def test_apply_returns_a_new_model_with_provenance(model):
    new = model.apply([CalUpdate("calib.swaps.M1-S4.gain", 3000, source="JOB-1")])
    assert new.calib.swaps["M1-S4"].gain == 3000
    assert model.calib.swaps["M1-S4"].gain != 3000  # the old model is unchanged
    assert new.provenance["calib.swaps.M1-S4.gain"].endswith("| JOB-1")


def test_apply_refuses_an_unknown_field_but_takes_scratch_and_dict_keys(model):
    with pytest.raises(KeyError, match="no field"):
        model.apply([CalUpdate("calib.qubit.f_gee_mhz", 1.0)])
    new = model.apply([CalUpdate("scratch.my_new_knob", 0.5),
                       CalUpdate("calib.readout.confusion.multiparity_man1", [1.0] * 16)])
    assert new.scratch["my_new_knob"] == 0.5


def test_apply_validates(model):
    with pytest.raises(ValidationError):
        model.apply([CalUpdate("calib.swaps.M1-S4.gain", -5)])
