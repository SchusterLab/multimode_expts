"""Seed rules of the storage swaps and the Floquet pulses (theory/storage_seeds.py) on the stored bf5 tables of the
three bias points (tests/data/storage_fits/tables.json, tools/storage_fixture.py; labdev read only): the M1-Sj swap
tables of flux-0.15mA (12-12), flux-0.40mA (12-14) and flux-0.45mA (12-13, S1-S3 swap there), the 0.15 mA Floquet
table (12-08 to 12-12) and the spectroscopy lines of the autocal runs.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from theory.storage_seeds import (
    chevron_window,
    fit_shift,
    floquet_freq,
    floquet_gain,
    pi_at_gain,
    reference_offset,
    seed_from_m1_shift,
    seed_from_reference,
    swap_freq_at_gain,
    swap_rabi_window,
    swap_seed_from_spec,
)

T = json.loads((Path(__file__).parent / "data" / "storage_fits" / "tables.json").read_text())["branches"]
MODES = [f"M1-S{k}" for k in range(1, 8)]
CAL = {"flux-0.15mA": MODES, "flux-0.40mA": MODES, "flux-0.45mA": MODES[:3]}      # swaps calibrated at each bias


def table(br, rows=None):
    last = T[br]["last"]["storage"]
    return {m: last[m]["freq"] for m in (rows or CAL[br])}


def m2(br):
    return {f"M1-S{k}": T[br]["last"]["storage"][f"M2-S{k}"]["freq"] for k in range(1, 8)}


@pytest.mark.parametrize("br", sorted(CAL))
def test_m2_offset_seed_leave_one_out(br):
    """Finding 5: M1-Sj - M2-Sj is steady across the modes at one bias (0.15 mA 166.0, 0.40 mA 176.1, 0.45 mA 177.3
    MHz; spread 0.2-0.6 MHz). Each calibrated swap from the others: within 1.4 MHz (S6 at 0.40 mA: -1.3; S7 at 0.15
    mA: +1.1), well inside the 6 MHz change limit of the spectroscopy."""
    known = table(br)
    for k in known:
        seed = seed_from_reference(m2(br), {j: v for j, v in known.items() if j != k})[k]
        assert abs(seed - known[k]) < 1.4, (br, k, seed - known[k])
    off, spread, n = reference_offset(m2(br), known)
    assert 165 < off < 178 and spread < 0.7 and n == len(known)


def test_s7_at_040_found_by_the_offset():
    """0.40 mA: the stored S7 seed (1447.78) was 22 MHz off; the offset of S1-S6 puts it 0.2 MHz from the measured
    1425.62 MHz."""
    known = table("flux-0.40mA", MODES[:6])
    seed = seed_from_reference(m2("flux-0.40mA"), known)["M1-S7"]
    assert seed == pytest.approx(T["flux-0.40mA"]["last"]["storage"]["M1-S7"]["freq"], abs=0.3)
    assert abs(T["flux-0.40mA"]["first"]["storage"]["M1-S7"]["freq"] - seed) > 20


@pytest.mark.parametrize("new", ["flux-0.40mA", "flux-0.45mA"])
def test_seed_from_another_bias(new):
    """The 0.15 mA table as the reference: the common move of the other modes, within 2.1 MHz."""
    ref, known = table("flux-0.15mA"), table(new)
    for k in known:
        seed = seed_from_reference(ref, {j: v for j, v in known.items() if j != k})[k]
        assert abs(seed - known[k]) < 2.1, (new, k, seed - known[k])


@pytest.mark.parametrize("old, new, tol", [("flux-0.15mA", "flux-0.40mA", 2.0), ("flux-0.40mA", "flux-0.45mA", 0.8)])
def test_seed_from_the_m1_shift(old, new, tol):
    """No mode known yet: the swaps move against M1 (swap = f_S - f_M1). 0.15 -> 0.40 mA (M1 -11.0 MHz): 0.0 to
    +1.9 MHz off; 0.40 -> 0.45 mA (M1 -1.3 MHz): -0.3 to +0.7 MHz."""
    a, b = table(old), table(new)
    for k in b:
        err = seed_from_m1_shift(a[k], T[old]["m1_f_ge"], T[new]["m1_f_ge"]) - b[k]
        assert abs(err) < tol, (k, err)
    # wrong sign of the rule: much worse
    assert max(abs(a[k] + (T[new]["m1_f_ge"] - T[old]["m1_f_ge"]) - b[k]) for k in b) > 2 * tol


def test_spec_seed_keeps_the_swap_near_the_line():
    assert swap_seed_from_spec(878.66, 879.12) == (879.12, "swap frequency kept (weak line within SPEC_KEEP)")
    assert swap_seed_from_spec(1425.91, 1447.78)[0] == 1425.91


def test_shift_model_at_s6_040():
    """Finding 15, 0.40 mA M1-S6: chevron f0 1247.067 MHz at gain 1500 (cc4hh), 1247.425 at 3000 (c7mqr.2), pi 14.71
    and 7.41 us (length Rabis cc4hh.5, c7mqr.3). Rate linear in the gain: pi(3000) from pi(1500) within 1 %. The swap
    at the old working gain 7336 sits near 1249.8 MHz, above the chevron window of cdk79 (1246.52-1247.72) that failed
    there."""
    pts = [(1500, 1247.067), (3000, 1247.425)]
    f0, a = fit_shift(pts)
    assert a > 0 and swap_freq_at_gain(pts, 2987) == pytest.approx(1247.4218, abs=0.01)   # the converged EA value
    f7336 = swap_freq_at_gain(pts, 7336)
    assert 1249.5 < f7336 < 1250.1 and f7336 > 1247.72
    assert pi_at_gain(14.71, 1500, 3000) == pytest.approx(7.41, rel=0.01)
    w = chevron_window(f7336, pi_at_gain(7.41, 3000, 7336))
    assert w["sweep_start"] < f7336 < w["sweep_stop"] and w["sweep_npts"] == 11
    assert np.isnan(fit_shift([(1500, 1247.0)])[0])


def test_windows_scale_with_the_swap():
    """Findings 16 and 12: S4 (pi 1.68 us) and S6 at gain 3000 (pi 7.41 us)."""
    s4, s6 = chevron_window(878.81, 1.68), chevron_window(1247.42, 7.41)
    rabi4, rabi6 = 1 / (2 * 1.68), 1 / (2 * 7.41)
    for w, rabi, pi in ((s4, rabi4, 1.68), (s6, rabi6, 7.41)):
        step = (w["sweep_stop"] - w["sweep_start"]) / (w["sweep_npts"] - 1)
        assert step / rabi == pytest.approx(0.6)                       # the stored accepted maps: 0.27-1.05
        assert (w["start"] + w["step"] * (w["expts"] - 1)) * rabi == pytest.approx(1.5, rel=0.01)   # periods
    r = swap_rabi_window(2.49)                                           # 0.40 mA M1-S5: pi 2.49 us
    span = r["step"] * (r["expts"] - 1)
    assert span == pytest.approx(3 * 2.49) and 2 * 2.49 / r["step"] > 6 * 5


def test_floquet_gain_rule_at_015():
    """Finding 14: the Floquet gain from the swap (rate linear in gain, L_eff = length + 3 ramp sigma): the
    calibrated 0.15 mA Floquet gains of S1, S3, S4, S5, S7 within 0.5 %, S6 within 3.5 %; S2 is 23 % off (its stored
    swap pi may belong to another pulse)."""
    st, fl = T["flux-0.15mA"]["last"]["storage"], T["flux-0.15mA"]["last"]["floquet"]
    for k, tol in ((1, 0.005), (3, 0.005), (4, 0.005), (5, 0.005), (6, 0.035), (7, 0.005), (2, 0.25)):
        r = f"M1-S{k}"
        g = floquet_gain(st[r]["gain"], st[r]["pi"], fl[r]["pi_frac"], fl[r]["length"], fl[r]["ramp_sigma"])
        assert g / fl[r]["gain"] - 1 == pytest.approx(0, abs=tol), (r, g, fl[r]["gain"])


def test_floquet_freq_rule_at_015():
    """Finding 14: the Floquet frequency from the shift model through the gain-1000 spectroscopy line (12-12) and the
    swap: the calibrated 0.15 mA Floquet frequencies of S4-S7 within 20 kHz (1, 8, 17, 13 kHz). The Floquet pulse at
    about 0.45 of the swap gain sits 0.19-0.51 MHz below the swap."""
    st, fl = T["flux-0.15mA"]["last"]["storage"], T["flux-0.15mA"]["last"]["floquet"]
    lines = {d["row"]: d for d in T["flux-0.15mA"]["spec_lines"]}
    assert sorted(lines) == ["M1-S4", "M1-S5", "M1-S6", "M1-S7"]
    for r, d in lines.items():
        f = floquet_freq(d["weak"], d["gain"], st[r]["freq"], st[r]["gain"], fl[r]["gain"])
        assert abs(f - fl[r]["freq"]) < 0.020, (r, 1e3 * (f - fl[r]["freq"]))
        assert 0.15 < st[r]["freq"] - fl[r]["freq"] < 0.55
