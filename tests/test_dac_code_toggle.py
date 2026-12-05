"""Envelope builder of experiments/single_qubit/dac_code_toggle.py."""

import numpy as np
import pytest

from experiments.single_qubit.dac_code_toggle import GAIN_INPUT, build_envelope, code14_to_env

FS = 6389.76
F_GE = 3563.123871830678


def dac_code(env, rounding):
    """Generator input-mode output (signal_gen.v: floor(env * gain / 2^15)), then 16 -> 14 bit."""
    out = np.floor(np.asarray(env) * GAIN_INPUT / 2**15)
    return np.floor(out / 4) if rounding == "trunc" else np.round(out / 4)


@pytest.mark.parametrize("rounding", ["trunc", "round"])
def test_code_mapping_is_exact(rounding):
    k = np.arange(-8192, 8192)
    assert np.array_equal(dac_code(code14_to_env(k), rounding), k)


@pytest.mark.parametrize("lo,hi", [(-1, 0), (0, 1), (-2, -1), (224, 225), (255, 256), (2047, 2048)])
def test_toggle_holds_only_two_codes(lo, hi):
    spec = dict(kind="toggle", lo=lo, hi=hi, t_on_us=3.5, ramp_us=0.25)
    env = build_envelope(spec, FS, F_GE)
    assert len(env) % 16 == 0
    n_on = int(round(3.5 * FS))
    n_pre = int(round(0.25 * FS)) if abs(lo) > 2 else 0
    codes = dac_code(env[n_pre:n_pre + n_on], "trunc")
    assert set(np.unique(codes)) == {lo, hi}
    # both codes about half the time; ramps (codes away from 0) start and end near code 0
    assert 0.4 < np.mean(codes == hi) < 0.6
    if n_pre:
        assert abs(dac_code(env[:1], "trunc")[0]) <= 1
        assert abs(dac_code(env[-1:], "trunc")[0]) <= 1


def test_ramp_is_monotonic_and_small_steps():
    env = build_envelope(dict(kind="baseline", base=228), FS, F_GE)
    codes = dac_code(env, "trunc")
    n_ramp = int(round(0.25 * FS))
    up = codes[:n_ramp]
    assert np.all(np.diff(up) >= 0) and np.max(np.diff(up)) <= 1
    assert len(env) <= 32768


def test_sine_center_and_amplitude():
    env = build_envelope(dict(kind="sine", amp=8, center=0), FS, F_GE)
    assert env.max() == 8 and env.min() == -8
